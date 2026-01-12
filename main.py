import streamlit as st
import cv2
import pytesseract
import re
import numpy as np
from datetime import datetime, timedelta
from ics import Calendar, Event
import sys
import os

# ================= CẤU HÌNH =================
# Nếu chạy trên Windows (Local), trỏ đúng đường dẫn
if sys.platform.startswith('win'):
    # Sửa lại đường dẫn này nếu cài ở chỗ khác
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
else:
    # Trên Cloud (Linux)
    pytesseract.pytesseract.tesseract_cmd = 'tesseract'

SCALE_FACTOR = 3.0 
PADDING_SIZE = 25 

# ==========================================
# CÁC HÀM XỬ LÝ ẢNH (GIỮ NGUYÊN V50)
# ==========================================

def cut_taskbar_v50(img):
    """Cắt Taskbar thông minh (V50 Logic)"""
    h, w, _ = img.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    scan_h = int(h * 0.2)
    roi = gray[h - scan_h:, :]
    
    _, thresh = cv2.threshold(roi, 200, 255, cv2.THRESH_BINARY_INV)
    row_sums = np.sum(thresh, axis=1)
    threshold_solid = w * 255 * 0.8 
    
    candidate_cut_y = -1
    for i, val in enumerate(row_sums):
        if val > threshold_solid:
            candidate_cut_y = i; break
            
    if candidate_cut_y == -1: return img

    # Safety Check
    suspect_area = roi[candidate_cut_y:, :]
    _, gaps_mask = cv2.threshold(suspect_area, 230, 255, cv2.THRESH_BINARY)
    col_sums = np.sum(gaps_mask, axis=0)
    h_suspect = suspect_area.shape[0]
    is_gap_column = col_sums > (h_suspect * 255 * 0.9)
    gap_pixels = np.sum(is_gap_column)
    
    if gap_pixels > 10: return img 
    
    real_cut_y = max(0, (h - scan_h) + candidate_cut_y - 5)
    return img[:real_cut_y, :]

def preprocess_image_from_bytes(file_bytes):
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    
    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    
    img_no_taskbar = cut_taskbar_v50(img)
    
    img_padded = cv2.copyMakeBorder(
        img_no_taskbar, 
        top=PADDING_SIZE, bottom=PADDING_SIZE, left=PADDING_SIZE, right=PADDING_SIZE, 
        borderType=cv2.BORDER_CONSTANT, value=[255, 255, 255] 
    )
    return img_padded

def detect_timeline_separator(gray_img, h_img, w_img):
    thresh = cv2.adaptiveThreshold(gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 51, 15)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h_img // 20))
    vertical_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)
    contours, _ = cv2.findContours(vertical_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h > h_img * 0.3 and (w_img * 0.02 < x < w_img * 0.15):
            candidates.append(x + w)
    if candidates: return max(candidates)
    else: return 0

def create_smart_mask(img):
    h_img, w_img, _ = img.shape
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]
    _, s_mask = cv2.threshold(s_channel, 10, 255, cv2.THRESH_BINARY)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    text_mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    raw_mask = cv2.bitwise_or(s_mask, text_mask)
    
    cut_x = detect_timeline_separator(gray, h_img, w_img)
    if cut_x > 0:
        raw_mask[:, :max(0, cut_x - 2)] = 0
    
    _, white_gaps = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    h_gaps = cv2.morphologyEx(white_gaps, cv2.MORPH_OPEN, h_kernel)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20)) 
    v_gaps = cv2.morphologyEx(white_gaps, cv2.MORPH_OPEN, v_kernel)
    all_cuts = cv2.bitwise_or(h_gaps, v_gaps)
    all_cuts = cv2.dilate(all_cuts, np.ones((3,3), np.uint8), iterations=1)
    
    final_mask = cv2.subtract(raw_mask, all_cuts)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 1))
    final_mask = cv2.dilate(final_mask, connect_kernel, iterations=1)
    return final_mask

def extract_slots_memory(img, progress_callback=None):
    """
    Extract slots from image in memory.
    """
    # Upscale
    img_big = cv2.resize(img, None, fx=SCALE_FACTOR, fy=SCALE_FACTOR, interpolation=cv2.INTER_CUBIC)
    h_img, w_img, _ = img_big.shape
    
    final_mask = create_smart_mask(img_big)
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    col_width = w_img / 6.0 
    slots = []
    min_area = (w_img * h_img) * 0.002
    processed_boxes = []
    
    total_contours = len(contours)
    
    for i, cnt in enumerate(contours):
        if progress_callback:
            progress_callback(i / total_contours)
        
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Filter Logic V50
        status = "PASS"
        if w * h < min_area: status = "FAIL"
        elif w < 50: status = "FAIL"
        elif h > 100 and w < 30: status = "FAIL"
        
        real_padding = PADDING_SIZE * SCALE_FACTOR
        if y < real_padding / 2: status = "FAIL" 
        
        is_near_top = (y < real_padding + h_img * 0.05)
        is_short = (h < h_img * 0.08)
        if is_near_top and is_short: status = "FAIL"
        
        if status != "PASS": continue

        # Dedup logic
        is_inner = False
        center_x, center_y = x + w/2, y + h/2
        for (px, py, pw, ph) in processed_boxes:
            if px < center_x < px + pw and py < center_y < py + ph:
                is_inner = True; break
        if is_inner: continue
        processed_boxes.append((x, y, w, h))
        
        roi = img_big[y:y+h, x:x+w]
        if roi.size == 0: continue
        
        # OCR Logic
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_res = cv2.resize(roi_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)
        _, roi_bin = cv2.threshold(roi_res, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        found = False
        for psm in [6, 3]:
            if found: break
            try:
                text = pytesseract.image_to_string(roi_bin, config=f'--psm {psm}')
                clean_text = text.replace('O', '0').replace('o', '0').replace('l', '1').replace('I', '1')
                
                pattern = r'(\d{1,2}[:h., ]{1,2}\d{2}).{0,50}?(\d{1,2}[:h., ]{1,2}\d{2})'
                match = re.search(pattern, clean_text, re.DOTALL)
                
                if match:
                    def parse_t(t):
                        t = re.sub(r'[h., ]+', ':', t).replace('::', ':')
                        p = t.split(':')
                        if len(p) >= 2:
                            return int(p[0]), int(p[1]), f"{int(p[0]):02d}:{int(p[1]):02d}"
                        return None, None, None

                    sh, sm, s_std = parse_t(match.group(1))
                    eh, em, e_std = parse_t(match.group(2))
                    
                    if s_std and e_std:
                        if eh < sh: eh += 12
                        duration = (eh*60+em) - (sh*60+sm)
                        if duration > 15 and duration < 480:
                            center_x = x + w/2
                            day_index = int(center_x // col_width)
                            day_index = max(0, min(day_index, 5))
                            
                            slots.append({
                                'weekday': day_index,
                                'start_time': s_std,
                                'end_time': f"{eh:02d}:{em:02d}",
                                'raw_text': clean_text
                            })
                            found = True
            except: pass
            
    return slots

def create_calendar_from_slots(all_slots, start_date, end_date):
    """
    Tạo lịch từ danh sách slots (có thể gộp từ nhiều ảnh)
    """
    cal = Calendar()
    
    current_date = start_date
    delta_day = timedelta(days=1)
    added_keys = set()
    vietnam_offset = timedelta(hours=7)
    
    # Duyệt từ ngày bắt đầu đến ngày kết thúc
    while current_date <= end_date:
        current_weekday = current_date.weekday()
        for slot in all_slots:
            if slot['weekday'] == current_weekday:
                key = f"{current_date}_{slot['start_time']}"
                if key not in added_keys:
                    try:
                        e = Event()
                        e.name = "Môn Học" 
                        sh, sm = map(int, slot['start_time'].split(':'))
                        eh, em = map(int, slot['end_time'].split(':'))
                        
                        dt_begin = current_date.replace(hour=sh, minute=sm, second=0)
                        dt_end = current_date.replace(hour=eh, minute=em, second=0)
                        
                        e.begin = dt_begin - vietnam_offset
                        e.end = dt_end - vietnam_offset
                        cal.events.add(e)
                        added_keys.add(key)
                    except: pass
        current_date += delta_day
    return cal

# ================= MAIN STREAMLIT APP =================

def main():
    st.set_page_config(page_title="TKB to ICS Converter", page_icon="📅", layout="wide")
    
    st.title("📅 Công Cụ Chuyển Đổi TKB sang Lịch (.ics)")
    st.markdown("""
    **Hướng dẫn:**
    1. Chọn **nhiều ảnh** TKB cùng lúc (nếu TKB dài).
    2. Chọn **Ngày bắt đầu** và **Ngày kết thúc** học kỳ.
    3. Nhấn **Xử lý** và tải file `.ics` về.
    """)
    
    # --- CẤU HÌNH INPUT ---
    col1, col2 = st.columns(2)
    with col1:
        # Widget chọn Ngày
        d_start = st.date_input("Ngày Bắt Đầu Học Kỳ", datetime.now())
        start_date = datetime.combine(d_start, datetime.min.time())
    with col2:
        # Widget chọn Ngày Kết Thúc (Thay cho số tuần)
        default_end = d_start + timedelta(weeks=15)
        d_end = st.date_input("Ngày Kết Thúc Học Kỳ", default_end)
        end_date = datetime.combine(d_end, datetime.min.time())

    # Widget Upload Multiple Files
    uploaded_files = st.file_uploader(
        "Upload ảnh TKB (Chọn nhiều ảnh được)", 
        type=['jpg', 'jpeg', 'png'], 
        accept_multiple_files=True
    )

    if uploaded_files:
        st.divider()
        st.subheader(f"📸 Đã chọn {len(uploaded_files)} ảnh")
        
        # Danh sách để gom tất cả các slot từ các ảnh
        all_slots_combined = []
        
        # Xử lý từng ảnh
        # Nút bấm xử lý tổng
        if st.button('🚀 Bắt đầu Xử lý Tất cả', type="primary"):
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            total_files = len(uploaded_files)
            
            for idx, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Đang xử lý ảnh {idx+1}/{total_files}: {uploaded_file.name}...")
                
                # Đọc và tiền xử lý
                file_bytes = uploaded_file.read()
                processed_img = preprocess_image_from_bytes(file_bytes)
                
                # Hiển thị ảnh tiền xử lý (Dùng Expander để Toggle)
                with st.expander(f"👁️ Xem ảnh đã tiền xử lý: {uploaded_file.name}"):
                    st.image(
                        processed_img, 
                        caption=f"Ảnh đã cắt Taskbar & Thêm viền ({uploaded_file.name})", 
                        use_column_width=True
                    )
                
                # Trích xuất dữ liệu
                slots = extract_slots_memory(processed_img)
                all_slots_combined.extend(slots)
                
                # Cập nhật thanh tiến trình
                progress_bar.progress((idx + 1) / total_files)
            
            status_text.text("Đang tạo file lịch...")
            
            # --- TỔNG HỢP KẾT QUẢ ---
            if not all_slots_combined:
                st.error("Không tìm thấy môn học nào trong các ảnh đã upload!")
            else:
                st.success(f"✅ Hoàn tất! Tìm thấy tổng cộng {len(all_slots_combined)} tiết học từ {total_files} ảnh.")
                
                # Tạo Calendar chung
                cal = create_calendar_from_slots(all_slots_combined, start_date, end_date)
                ics_content = cal.serialize()
                
                # Nút Download
                st.download_button(
                    label="📥 TẢI FILE LỊCH (.ICS)",
                    data=ics_content,
                    file_name="Lich_Hoc_Tong_Hop.ics",
                    mime="text/calendar"
                )
                
                # Hiển thị bảng chi tiết
                with st.expander("📋 Xem danh sách chi tiết các tiết học"):
                    # Sort theo Thứ -> Giờ
                    all_slots_combined.sort(key=lambda x: (x['weekday'], x['start_time']))
                    days_map = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7"]
                    
                    for slot in all_slots_combined:
                        st.write(f"**{days_map[slot['weekday']]}**: {slot['start_time']} - {slot['end_time']}")

if __name__ == "__main__":
    main()