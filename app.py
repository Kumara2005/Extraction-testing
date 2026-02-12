import streamlit as st
import asyncio
import os
import json
import google.generativeai as genai
from pdf2image import convert_from_bytes
from google.api_core.exceptions import ResourceExhausted

# --- Page Configuration ---
st.set_page_config(
    page_title="AutoGrader OCR Engine",
    page_icon="📝",
    layout="wide"
)

# --- Session State Management ---
if "extraction_results" not in st.session_state:
    st.session_state.extraction_results = None

# --- Configuration & Sidebar ---
st.sidebar.title("⚙️ Settings")
api_key = st.sidebar.text_input("Gemini API Key", type="password")

if not api_key:
    # Try to load from environment variable as fallback
    api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    genai.configure(api_key=api_key)
    st.sidebar.success("API Key Configured")
else:
    st.sidebar.warning("Please enter your Gemini API Key to proceed.")

# --- Gemini Configuration ---
MODEL_NAME = "gemini-2.5-flash"
GENERATION_CONFIG = genai.GenerationConfig(
    response_mime_type="application/json",
    temperature=0.1,
)

SYSTEM_PROMPT = """
You are an expert OCR engine for academic answer sheets. 
1. Transcribe text exactly as written.
2. Detect Math/Chemical formulas and convert them to LaTeX (enclosed in $...$).
3. Represent tables as HTML <table> strings.
4. If a diagram exists, describe it in [square brackets].

Return JSON:
{
  "page_content": [
    {
      "type": "text | formula | table | diagram",
      "content": "extracted content",
      "confidence": "high | medium"
    }
  ]
}
"""

# --- Async Processing Logic ---
async def process_page_async(sem, image, page_num):
    """Async worker to process a single page."""
    async with sem:
        try:
            model = genai.GenerativeModel(MODEL_NAME, system_instruction=SYSTEM_PROMPT)
            
            # Run the API call
            response = await model.generate_content_async(
                [image], 
                generation_config=GENERATION_CONFIG
            )
            
            data = json.loads(response.text)
            return {"page": page_num, "status": "success", "data": data.get("page_content", [])}
            
        except ResourceExhausted:
            return {"page": page_num, "status": "error", "error": "Rate Limit Hit"}
        except Exception as e:
            return {"page": page_num, "status": "error", "error": str(e)}

async def main_async_processor(images):
    """Orchestrator for parallel processing."""
    # Limit concurrency to 3 to avoid hitting free tier limits instantly
    sem = asyncio.Semaphore(3)
    tasks = [process_page_async(sem, img, i+1) for i, img in enumerate(images)]
    
    # Progress bar integration
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    results = []
    # Use as_completed to update progress bar in real-time
    for i, future in enumerate(asyncio.as_completed(tasks)):
        result = await future
        results.append(result)
        progress = (i + 1) / len(images)
        progress_bar.progress(progress)
        status_text.text(f"Processed page {result['page']} of {len(images)}")
    
    # Sort results because as_completed returns them out of order
    results.sort(key=lambda x: x["page"])
    return results

# --- Main UI ---
st.title("📝 Automated Answer Sheet Extractor")
st.markdown("Upload handwritten answer sheets (PDF) to extract **Text, Tables, and LaTeX Formulas**.")

uploaded_file = st.file_uploader("Upload Answer Sheet (PDF)", type=["pdf"])

if uploaded_file and api_key:
    if st.button("🚀 Process Answer Sheet"):
        with st.spinner("Converting PDF to images..."):
            try:
                # Convert bytes directly to images (no temp file needed)
                images = convert_from_bytes(uploaded_file.read())
                st.info(f"PDF loaded successfully. Found {len(images)} pages.")
            except Exception as e:
                st.error(f"Error reading PDF. Is Poppler installed? Error: {e}")
                st.stop()

        with st.spinner("Analyzing handwriting with Gemini 1.5 Pro..."):
            # Run the async event loop
            results = asyncio.run(main_async_processor(images))
            st.session_state.extraction_results = {"results": results, "images": images}
            st.success("Extraction Complete!")

# --- Results Display ---
if st.session_state.extraction_results:
    data = st.session_state.extraction_results["results"]
    images = st.session_state.extraction_results["images"]

    # Iterate through pages
    for page_res in data:
        page_num = page_res['page']
        content_items = page_res.get('data', [])
        
        with st.expander(f"📄 Page {page_num} Results", expanded=True):
            col1, col2 = st.columns([1, 1.5])
            
            # Left Column: Original Image
            with col1:
                st.image(images[page_num-1], caption=f"Original Page {page_num}", use_container_width=True)
            
            # Right Column: Extracted Content
            with col2:
                st.markdown("### Extracted Data")
                
                if page_res['status'] == 'error':
                    st.error(f"Error: {page_res.get('error')}")
                    continue

                for item in content_items:
                    c_type = item['type']
                    content = item['content']

                    if c_type == 'formula':
                        st.info("🧮 **Formula:**")
                        st.latex(content)  # Streamlit native LaTeX renderer
                        
                    elif c_type == 'table':
                        st.warning("📊 **Table Detected:**")
                        st.markdown(content, unsafe_allow_html=True) # Render HTML table
                        
                    elif c_type == 'diagram':
                        st.caption(f"🖼️ *Diagram Description: {content}*")
                        
                    else: # Text
                        st.write(content)
                        
                # Debug view for raw JSON
                with st.popover("View Raw JSON"):
                    st.json(content_items)