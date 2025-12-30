import sys
import re
import cv2
import torch
import numpy as np
import pytesseract
from pathlib import Path
from PIL import Image
from pdf2image import convert_from_path

# Try importing PaddleOCR, handle if missing
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PADDLE_AVAILABLE = False
    print("Warning: paddleocr not installed. Paddle detection unavailable.")

# Try importing Transformers, handle if missing
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# ----------------------------
# CONFIGURATION
# ----------------------------
# Options: 'paddle', 'cv2' (legacy contours/projection)
DETECTION_METHOD = 'paddle' 

# Options: 'trocr', 'tesseract'
RECOGNITION_METHOD = 'trocr' 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Global model cache
_paddle_detector = None
_trocr_processor = None
_trocr_model = None

# ----------------------------
# INITIALIZATION HELPERS
# ----------------------------

def get_paddle_detector():
    global _paddle_detector
    if _paddle_detector is None and PADDLE_AVAILABLE:
        # lang='en' is standard. use_angle_cls helps if text is rotated.
        # show_log=False keeps console clean.
        _paddle_detector = PaddleOCR( lang='en')
    return _paddle_detector

def get_trocr_model():
    global _trocr_processor, _trocr_model
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("Transformers library not installed.")
    
    if _trocr_processor is None:
        print(f"Loading TrOCR model on {DEVICE}...")
        _trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
        _trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to(DEVICE)
        _trocr_model.eval()
        print("TrOCR loaded.")
    return _trocr_processor, _trocr_model

def preprocess_for_trocr(img: Image.Image) -> Image.Image:
    """Upscales image for better transformer recognition."""
    img = img.convert("RGB")
    return img.resize((img.width * 2, img.height * 2), Image.BICUBIC)

# ----------------------------
# DETECTION STRATEGIES (Find Lines)
# ----------------------------

def detect_lines_paddle(img: Image.Image):
    """
    Uses PaddleOCR for detection.
    Robust Mode: Auto-detects output structure (flat vs nested) to prevent errors.
    """
    detector = get_paddle_detector()
    if not detector:
        return []

    # Paddle expects numpy BGR
    img_np = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    
    # Run full OCR (args-free to avoid keyword errors)
    try:
        results = detector.ocr(img_np)
    except Exception as e:
        print(f"PaddleOCR internal error: {e}")
        return []

    # ---------------------------------------------------------
    # DYNAMIC STRUCTURE PARSING
    # ---------------------------------------------------------
    # Paddle results can be:
    # Type A (Nested): [ [ [box, (txt, scr)], [box, (txt, scr)] ] ]  <-- standard for 1 image
    # Type B (Flat):   [ [box, (txt, scr)], [box, (txt, scr)] ]      <-- sometimes happens
    # Type C (Empty):  [ None ] or []
    
    if not results:
        return []
    
    # Normalize to a flat list of line_items: [ [box, (txt, scr)], ... ]
    line_items = []
    
    # Check if results[0] is the list of lines (Type A) or a line itself (Type B)
    if isinstance(results[0], list):
        # Check depth: Is the first element of results[0] a box (list) or a point (list of floats)?
        # A box is a list of 4 points.
        first_item = results[0]
        
        if len(first_item) > 0 and isinstance(first_item[0], list):
             # It looks like Type A: results[0] contains the lines
             line_items = results[0]
        else:
             # It looks like Type B: results itself is the list of lines
             line_items = results
    else:
        # Unexpected format (e.g. None)
        if results[0] is None:
            return []
        line_items = results

    # ---------------------------------------------------------
    # EXTRACTION
    # ---------------------------------------------------------
    rects = []
    
    for item in line_items:
        # item structure should be: [box, (text, score)]
        # box structure: [[x,y], [x,y], [x,y], [x,y]]
        
        if not isinstance(item, list) or len(item) < 1:
            continue
            
        box = item[0] 
        
        # Safety check: ensure box is actually a list of points, not text
        if not isinstance(box, list):
            continue

        try:
            pts = np.array(box, dtype=np.float32)
            
            x_min = int(min(pts[:, 0]))
            y_min = int(min(pts[:, 1]))
            x_max = int(max(pts[:, 0]))
            y_max = int(max(pts[:, 1]))
            
            # Filter tiny noise
            if (x_max - x_min) > 20 and (y_max - y_min) > 10:
                rects.append((x_min, y_min, x_max, y_max))
        except Exception:
            # If conversion fails, it's garbage data; skip it
            continue

    # Sort top-to-bottom (Reading Order)
    rects.sort(key=lambda r: r[1])

    crops = []
    for (x1, y1, x2, y2) in rects:
        # Clamp to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.width, x2), min(img.height, y2)
        
        crops.append(img.crop((x1, y1, x2, y2)))
        
    print(f"[Paddle] Detected {len(crops)} lines.")
    return crops



    
def detect_lines_cv2_hybrid(img: Image.Image):
    """
    Legacy Non-ML method: Tries Contours -> Projection -> Fallback Slicing.
    """
    img_np = np.array(img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    
    # 1. Contour Detection
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 2))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    lines = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / max(h, 1)
        if h > 15 and w > 80 and aspect > 3:
            lines.append((y, img.crop((x, y, x + w, y + h))))
    
    if len(lines) >= 3:
        lines.sort(key=lambda x: x[0])
        print(f"[CV2] Contour lines: {len(lines)}")
        return [l[1] for l in lines]

    # 2. Projection Profile (Histogram)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    horizontal_sum = bw.sum(axis=1)
    threshold = 0.15 * horizontal_sum.max()
    blank_rows = horizontal_sum < threshold
    
    proj_lines = []
    start = None
    for i, is_blank in enumerate(blank_rows):
        if not is_blank and start is None:
            start = i
        elif is_blank and start is not None:
            if i - start > 20:
                proj_lines.append(img.crop((0, start, img.width, i)))
            start = None
            
    if len(proj_lines) >= 3:
        print(f"[CV2] Projection lines: {len(proj_lines)}")
        return proj_lines

    # 3. Fallback Slicing
    slices = []
    slice_h = 80
    for y in range(0, img.height, slice_h):
        slices.append(img.crop((0, y, img.width, min(y + slice_h, img.height))))
    print(f"[CV2] Fallback slicing: {len(slices)}")
    return slices

# ----------------------------
# RECOGNITION STRATEGIES (Read Text)
# ----------------------------

@torch.no_grad()
def recognize_trocr(img: Image.Image) -> str:
    processor, model = get_trocr_model()
    img_processed = preprocess_for_trocr(img)
    
    pixel_values = processor(img_processed, return_tensors="pt").pixel_values.to(DEVICE)
    generated_ids = model.generate(pixel_values, max_length=64, num_beams=4, early_stopping=True)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()

def recognize_tesseract(img: Image.Image) -> str:
    # Page segmentation mode 7: Treat the image as a single text line.
    config = r'--psm 7' 
    return pytesseract.image_to_string(img, lang="eng", config=config).strip()

# ----------------------------
# MAIN PIPELINE
# ----------------------------

def process_image(img: Image.Image) -> str:
    # 1. Detection Phase
    if DETECTION_METHOD == 'paddle':
        lines = detect_lines_paddle(img)
    else:
        lines = detect_lines_cv2_hybrid(img)

    # 2. Recognition Phase
    texts = []
    for i, line_img in enumerate(lines):
        txt = ""
        try:
            if RECOGNITION_METHOD == 'trocr':
                txt = recognize_trocr(line_img)
            else:
                txt = recognize_tesseract(line_img)
        except Exception as e:
            print(f"Error reading line {i}: {e}")
        
        if txt:
            texts.append(txt)
            
    return "\n".join(texts)

def load_input(path: Path) -> str:
    print(f"Processing: {path}")
    if path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
        return process_image(Image.open(path))
    elif path.suffix.lower() == ".pdf":
        print("Converting PDF to images...")
        pages = convert_from_path(path, dpi=200)
        full_text = []
        for i, page in enumerate(pages):
            print(f"--- Page {i+1}/{len(pages)} ---")
            full_text.append(process_image(page))
        return "\n".join(full_text)
    else:
        raise ValueError("Unsupported file format")

# ----------------------------
# CHUNKING (Legacy Features)
# ----------------------------

def chunk_fixed(text, size=500):
    return [text[i:i+size] for i in range(0, len(text), size)]

def chunk_lines(text):
    return [l.strip() for l in text.splitlines() if l.strip()]

def chunk_paragraphs(text):
    return [p.strip() for p in text.split("\n\n") if p.strip()]

def chunk_by_heading(text):
    chunks, current = [], ""
    for line in text.splitlines():
        # Heuristic: Uppercase line > 2 chars
        if re.match(r"^[A-Z][A-Za-z\s]{2,}$", line.strip()):
            if current: chunks.append(current.strip())
            current = line + "\n"
        else:
            current += line + "\n"
    if current.strip(): chunks.append(current.strip())
    return chunks

def chunk_ocr_robust(text, min_len=200):
    chunks, buf = [], ""
    for line in text.splitlines():
        buf += " " + line.strip()
        if len(buf) > min_len:
            chunks.append(buf.strip())
            buf = ""
    if buf.strip(): chunks.append(buf.strip())
    return chunks

def chunk_diagram(text):
    chunks, current = [], ""
    for line in text.splitlines():
        if ":" in line:
            if current: chunks.append(current.strip())
            current = line + "\n"
        else:
            current += line + "\n"
    if current.strip(): chunks.append(current.strip())
    return chunks

def run_chunking_strategies(text):
    strategies = {
        "0_fixed": chunk_fixed(text),
        "1_lines": chunk_lines(text),
        "2_paragraphs": chunk_paragraphs(text),
        "3_heading": chunk_by_heading(text),
        "6_ocr_robust": chunk_ocr_robust(text),
        "7_diagram": chunk_diagram(text),
    }

    for name, chunks in strategies.items():
        print("\n" + "=" * 60)
        print(f"STRATEGY: {name} | CHUNKS: {len(chunks)}")
        print("=" * 60)
        for i, c in enumerate(chunks[:3]): # Show first 3 only
            print(f"\n--- Chunk {i+1} ---\n{c[:300]}...\n")

# ----------------------------
# ENTRY POINT
# ----------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ocr_script.py <image_or_pdf> [detect_method] [recog_method]")
        print("Example: python ocr_script.py doc.png paddle trocr")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    
    # Optional CLI overrides
    if len(sys.argv) > 2:
        DETECTION_METHOD = sys.argv[2] # 'paddle' or 'cv2'
    if len(sys.argv) > 3:
        RECOGNITION_METHOD = sys.argv[3] # 'trocr' or 'tesseract'

    print(f"Settings -> Detection: {DETECTION_METHOD} | Recognition: {RECOGNITION_METHOD}")

    try:
        final_text = load_input(input_path)
        
        print("\n" + "#" * 60)
        print("RAW OCR RESULT")
        print("#" * 60)
        print(final_text[:2000]) # Print first 2000 chars

        run_chunking_strategies(final_text)

    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()