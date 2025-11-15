import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import torch
import os
import time
from datetime import datetime # Để tạo tên tệp duy nhất

# --- Import các hàm từ tệp của bạn ---
try:
    from function.utils_rotate import deskew
    from function.helper import read_plate
    print("SUCCESS: Đã import thành công các hàm từ utils_rotate.py và helper.py")
except ImportError as e:
    print(f"ERROR: Không thể import từ function/utils_rotate.py hoặc function/helper.py: {e}")
    messagebox.showerror("Lỗi Import", f"Không thể import module cần thiết: {e}\nVui lòng kiểm tra thư mục 'function'.")
    exit()
# ------------------------------------

# --- Tải model một lần khi chương trình khởi động ---
yolo_LP_detect = None
yolo_license_plate = None
models_loaded = False
try:
    print("Đang tải model, vui lòng đợi...")
    yolo_LP_detect = torch.hub.load('yolov5', 'custom', path='model/LP_detector_nano_61.pt', force_reload=False, source='local', trust_repo=True)
    yolo_license_plate = torch.hub.load('yolov5', 'custom', path='model/LP_ocr_nano_62.pt', force_reload=False, source='local', trust_repo=True)
    yolo_license_plate.conf = 0.60
    models_loaded = True
    print("Tải model thành công!")
except Exception as e:
    messagebox.showerror("Lỗi tải Model", f"Không thể tải model YOLO.\nLỗi: {e}\nVui lòng kiểm tra đường dẫn và tệp model trong thư mục 'model'.")
# -------------------------------------------------

# --- Các biến toàn cục cho GUI, Webcam và Lưu ảnh ---
selected_image_path = None
original_image_cv = None
latest_processed_image_cv = None # Ảnh OpenCV đã xử lý để lưu

video_capture = None
webcam_running = False
prev_frame_time_wc = 0
after_id = None

RESULT_DIR = "result" # Thư mục lưu kết quả
os.makedirs(RESULT_DIR, exist_ok=True) # Tạo thư mục nếu chưa có

# --- Các hàm cho GUI ---

def select_image():
    global selected_image_path, original_image_cv, latest_processed_image_cv
    if webcam_running:
        messagebox.showwarning("Webcam đang chạy", "Vui lòng dừng webcam trước khi chọn ảnh.")
        return

    path = filedialog.askopenfilename(
        title="Chọn ảnh biển số",
        filetypes=(("JPEG files", "*.jpg;*.jpeg"), ("PNG files", "*.png"), ("All files", "*.*"))
    )
    if path:
        selected_image_path = path
        latest_processed_image_cv = None # Reset ảnh kết quả cũ
        btn_save_result.config(state=tk.DISABLED) # Vô hiệu hóa nút lưu khi chọn ảnh mới

        try:
            original_image_cv = cv2.imread(selected_image_path)
            if original_image_cv is None:
                messagebox.showerror("Lỗi đọc ảnh", f"Không thể đọc tệp ảnh: {selected_image_path}")
                selected_image_path = None; original_image_cv = None
                return

            display_image_on_label(original_image_cv, image_label_original, "Ảnh gốc")
            image_label_processed.config(image=None, text="Kết quả xử lý ảnh sẽ ở đây")
            image_label_processed.image = None
            result_text_label.config(text="Kết quả nhận dạng từ ảnh sẽ ở đây")
        except Exception as e:
            messagebox.showerror("Lỗi mở ảnh", f"Đã xảy ra lỗi khi mở ảnh: {e}")
            selected_image_path = None; original_image_cv = None

def display_image_on_label(img_cv, label_widget, label_text_prefix="Ảnh", is_webcam_feed=False):
    max_width = 480
    max_height = 360
    if is_webcam_feed:
        max_width = 640
        max_height = 480

    try:
        if img_cv is None or img_cv.size == 0:
            label_widget.config(text=f"{label_text_prefix}: Dữ liệu rỗng", image=None)
            label_widget.image = None
            return

        h, w = img_cv.shape[:2]
        if w == 0 or h == 0:
             label_widget.config(text=f"{label_text_prefix}: Kích thước không hợp lệ", image=None)
             label_widget.image = None
             return

        scale = min(max_width / w, max_height / h, 1.0)
        new_w, new_h = int(w * scale), int(h * scale)

        if new_w <= 0 or new_h <= 0: img_resized_cv = img_cv
        else: img_resized_cv = cv2.resize(img_cv, (new_w, new_h), interpolation=cv2.INTER_AREA)

        img_rgb = cv2.cvtColor(img_resized_cv, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tk = ImageTk.PhotoImage(img_pil)

        label_widget.config(image=img_tk, text="")
        label_widget.image = img_tk
    except Exception as e:
        print(f"Lỗi hiển thị ảnh ({label_text_prefix}): {e}")
        label_widget.config(text=f"Lỗi hiển thị {label_text_prefix}", image=None)
        label_widget.image = None

def process_single_frame(input_frame):
    global latest_processed_image_cv
    if not models_loaded:
        latest_processed_image_cv = input_frame # Lưu frame gốc nếu model lỗi
        return input_frame, "Model chưa sẵn sàng"

    frame_to_process_display = input_frame.copy()
    all_recognized_lp_texts_in_frame = set()

    try:
        plates_detected_yolo = yolo_LP_detect(input_frame, size=640)
        list_plates_coords = plates_detected_yolo.pandas().xyxy[0].values.tolist()

        if list_plates_coords: # Chỉ xử lý nếu có phát hiện biển số
            for i, plate_coords_data in enumerate(list_plates_coords):
                x_min = int(plate_coords_data[0])
                y_min = int(plate_coords_data[1])
                x_max = int(plate_coords_data[2])
                y_max = int(plate_coords_data[3])

                cv2.rectangle(frame_to_process_display, (x_min, y_min), (x_max, y_max), color=(0, 0, 225), thickness=2)
                lp_crop_img = input_frame[y_min:y_max, x_min:x_max]

                if lp_crop_img.size == 0: continue
                
                found_text_for_this_crop = False
                for cc_param in range(0, 2):
                    for ct_param in range(0, 2):
                        try:
                            deskewed_crop = deskew(lp_crop_img.copy(), change_cons=cc_param, center_thres=ct_param)
                            if deskewed_crop is None or deskewed_crop.size == 0: continue

                            lp_text = read_plate(yolo_license_plate, deskewed_crop)
                            if lp_text != "unknown" and lp_text.strip():
                                all_recognized_lp_texts_in_frame.add(lp_text)
                                cv2.putText(frame_to_process_display, lp_text, (x_min, y_min - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (36, 255, 12), 2)
                                found_text_for_this_crop = True
                                break
                        except Exception: pass
                    if found_text_for_this_crop: break
        
        result_string = ""
        if all_recognized_lp_texts_in_frame:
            result_string = "Phát hiện: " + ", ".join(sorted(list(all_recognized_lp_texts_in_frame)))
        
        latest_processed_image_cv = frame_to_process_display.copy() # Lưu ảnh đã xử lý
        btn_save_result.config(state=tk.NORMAL) # Kích hoạt nút lưu
        return frame_to_process_display, result_string

    except Exception as e:
        print(f"Lỗi trong process_single_frame: {e}")
        latest_processed_image_cv = input_frame.copy() # Lưu ảnh gốc nếu có lỗi xử lý
        btn_save_result.config(state=tk.NORMAL) # Vẫn cho phép lưu ảnh gốc
        return input_frame, "Lỗi xử lý frame"

def process_image_from_file():
    global latest_processed_image_cv
    if original_image_cv is None:
        messagebox.showwarning("Chưa chọn ảnh", "Vui lòng chọn một ảnh trước.")
        return
    if not models_loaded:
        messagebox.showerror("Lỗi Model", "Model chưa được tải. Vui lòng khởi động lại.")
        return

    btn_save_result.config(state=tk.DISABLED) # Vô hiệu hóa trong khi xử lý
    processed_img, result_text = process_single_frame(original_image_cv)
    
    if processed_img is not None:
        display_image_on_label(processed_img, image_label_processed, "Ảnh kết quả")
        # latest_processed_image_cv đã được cập nhật trong process_single_frame
        if latest_processed_image_cv is not None:
            btn_save_result.config(state=tk.NORMAL)
    else:
        image_label_processed.config(text="Lỗi xử lý ảnh", image=None)
        image_label_processed.image = None


    result_text_label.config(text="Kết quả từ ảnh: " + result_text if result_text else "Không nhận dạng được biển số từ ảnh.")

def save_result_image():
    global latest_processed_image_cv
    if latest_processed_image_cv is None:
        messagebox.showinfo("Không có gì để lưu", "Chưa có ảnh kết quả nào được xử lý.")
        return

    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"result_{timestamp}.jpg"
        save_path = os.path.join(RESULT_DIR, filename)
        
        cv2.imwrite(save_path, latest_processed_image_cv)
        messagebox.showinfo("Lưu thành công", f"Ảnh kết quả đã được lưu tại:\n{save_path}")
        print(f"Ảnh đã lưu: {save_path}")
    except Exception as e:
        messagebox.showerror("Lỗi lưu ảnh", f"Không thể lưu ảnh kết quả.\nLỗi: {e}")
        print(f"Lỗi khi lưu ảnh: {e}")

# --- Hàm cho Webcam ---
def start_webcam():
    global video_capture, webcam_running, prev_frame_time_wc, after_id, latest_processed_image_cv
    if not models_loaded:
        messagebox.showerror("Lỗi Model", "Model chưa được tải. Không thể bắt đầu webcam.")
        return
    if webcam_running:
        messagebox.showinfo("Thông báo", "Webcam đã đang chạy.")
        return

    try:
        cam_id = int(webcam_id_var.get())
    except ValueError:
        messagebox.showerror("Lỗi ID Webcam", "ID Webcam phải là một số nguyên (ví dụ: 0, 1).")
        return

    video_capture = cv2.VideoCapture(cam_id)
    if not video_capture.isOpened():
        messagebox.showerror("Lỗi Webcam", f"Không thể mở webcam ID: {cam_id}. Hãy thử ID khác.")
        video_capture = None
        return

    webcam_running = True
    prev_frame_time_wc = time.time()
    latest_processed_image_cv = None # Reset khi bắt đầu webcam
    print(f"Bắt đầu webcam ID: {cam_id}")

    btn_select_image.config(state=tk.DISABLED)
    btn_process_image.config(state=tk.DISABLED)
    webcam_id_spinbox.config(state=tk.DISABLED)
    btn_start_webcam.config(state=tk.DISABLED)
    btn_stop_webcam.config(state=tk.NORMAL)
    btn_save_result.config(state=tk.DISABLED) # Vô hiệu hóa cho đến khi có frame đầu tiên

    image_label_original.config(image=None, text="WEBCAM FEED")
    image_label_original.image = None
    image_label_processed.config(image=None, text="Chế độ Webcam không hiển thị kết quả riêng ở đây") # Khung này không dùng cho webcam
    image_label_processed.image = None

    update_webcam_feed()

def stop_webcam():
    global video_capture, webcam_running, after_id
    if not webcam_running: return

    webcam_running = False
    if after_id:
        root.after_cancel(after_id)
        after_id = None

    if video_capture:
        video_capture.release()
        video_capture = None
    print("Đã dừng webcam.")

    btn_select_image.config(state=tk.NORMAL)
    btn_process_image.config(state=tk.NORMAL)
    webcam_id_spinbox.config(state=tk.NORMAL)
    btn_start_webcam.config(state=tk.NORMAL)
    btn_stop_webcam.config(state=tk.DISABLED)
    # Nút lưu có thể vẫn active nếu frame cuối cùng đã được xử lý và lưu vào latest_processed_image_cv
    if latest_processed_image_cv is not None:
        btn_save_result.config(state=tk.NORMAL)
    else:
        btn_save_result.config(state=tk.DISABLED)


    image_label_original.config(text="Chưa có ảnh nào được chọn (Chế độ ảnh)")
    # image_label_processed.config(text="Kết quả sẽ hiển thị ở đây (Chế độ ảnh)") # Đã set ở trên

def update_webcam_feed():
    global video_capture, webcam_running, prev_frame_time_wc, after_id, latest_processed_image_cv
    if not webcam_running or not video_capture:
        return

    ret, frame = video_capture.read()
    if ret:
        new_frame_time_wc = time.time()
        fps = 1 / (new_frame_time_wc - prev_frame_time_wc) if (new_frame_time_wc - prev_frame_time_wc) > 0 else 0
        prev_frame_time_wc = new_frame_time_wc
        fps_text = f"FPS: {int(fps)}"

        processed_frame_wc, result_text_wc = process_single_frame(frame) # latest_processed_image_cv được cập nhật ở đây
        
        cv2.putText(processed_frame_wc, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        display_image_on_label(processed_frame_wc, image_label_original, "Webcam Feed", is_webcam_feed=True)
        result_text_label.config(text="Từ Webcam: " + result_text_wc if result_text_wc else "Từ Webcam: Không có phát hiện")
        
        # Kích hoạt nút lưu nếu chưa (sau frame đầu tiên)
        if btn_save_result['state'] == tk.DISABLED and latest_processed_image_cv is not None:
            btn_save_result.config(state=tk.NORMAL)


    if webcam_running:
        after_id = root.after(30, update_webcam_feed)


# --- Thiết lập giao diện Tkinter ---
root = tk.Tk()
root.title("Ứng dụng Nhận dạng Biển số xe (Ảnh & Webcam)")
root.geometry("1100x800") # Tăng chiều cao một chút cho nút lưu

main_frame = tk.Frame(root, padx=15, pady=15)
main_frame.pack(expand=True, fill=tk.BOTH)

controls_frame = tk.Frame(main_frame)
controls_frame.pack(pady=(0, 15), fill=tk.X)

image_controls_frame = tk.LabelFrame(controls_frame, text="Chế độ Ảnh", padx=10, pady=10)
image_controls_frame.pack(side=tk.LEFT, padx=(0, 10), fill=tk.Y)
btn_select_image = tk.Button(image_controls_frame, text="1. Chọn Ảnh", command=select_image, width=15, font=("Arial", 10))
btn_select_image.pack(pady=5)
btn_process_image = tk.Button(image_controls_frame, text="2. Xử lý Ảnh", command=process_image_from_file, width=15, font=("Arial", 10))
btn_process_image.pack(pady=5)

webcam_controls_frame = tk.LabelFrame(controls_frame, text="Chế độ Webcam", padx=10, pady=10)
webcam_controls_frame.pack(side=tk.LEFT, padx=(0,10), fill=tk.Y)
tk.Label(webcam_controls_frame, text="ID Webcam:").pack(side=tk.LEFT, padx=(0,5))
webcam_id_var = tk.StringVar(value="0")
webcam_id_spinbox = ttk.Spinbox(webcam_controls_frame, from_=0, to=5, textvariable=webcam_id_var, width=3)
webcam_id_spinbox.pack(side=tk.LEFT, padx=(0,10), pady=5)
btn_start_webcam = tk.Button(webcam_controls_frame, text="Bắt đầu", command=start_webcam, width=12, font=("Arial", 10))
btn_start_webcam.pack(side=tk.LEFT, padx=5, pady=5)
btn_stop_webcam = tk.Button(webcam_controls_frame, text="Dừng", command=stop_webcam, width=12, font=("Arial", 10), state=tk.DISABLED)
btn_stop_webcam.pack(side=tk.LEFT, padx=5, pady=5)

# Nút lưu kết quả - đặt ở khu vực điều khiển chung hoặc gần webcam
save_controls_frame = tk.LabelFrame(controls_frame, text="Lưu trữ", padx=10, pady=10)
save_controls_frame.pack(side=tk.LEFT, fill=tk.Y)
btn_save_result = tk.Button(save_controls_frame, text="Lưu Kết Quả Hiện Tại", command=save_result_image, width=20, font=("Arial", 10), state=tk.DISABLED)
btn_save_result.pack(pady=20) # Đặt giữa frame


display_area_frame = tk.Frame(main_frame)
display_area_frame.pack(pady=10, expand=True, fill=tk.BOTH)

frame_original_display = tk.LabelFrame(display_area_frame, text="Nguồn vào (Ảnh/Webcam)", padx=10, pady=10, font=("Arial", 10, "bold"))
frame_original_display.pack(side=tk.LEFT, padx=(0,10), expand=True, fill=tk.BOTH)
image_label_original = tk.Label(frame_original_display, text="Chưa có nguồn nào", anchor="center")
image_label_original.pack(expand=True, fill=tk.BOTH)

frame_processed_display = tk.LabelFrame(display_area_frame, text="Kết quả xử lý (Chế độ Ảnh)", padx=10, pady=10, font=("Arial", 10, "bold"))
frame_processed_display.pack(side=tk.RIGHT, padx=(10,0), expand=True, fill=tk.BOTH)
image_label_processed = tk.Label(frame_processed_display, text="Kết quả xử lý ảnh sẽ ở đây", anchor="center")
image_label_processed.pack(expand=True, fill=tk.BOTH)

result_text_label_container = tk.LabelFrame(main_frame, text="Thông tin nhận dạng", padx=10, pady=10, font=("Arial", 10, "bold"))
result_text_label_container.pack(pady=(15, 0), fill=tk.X)
result_text_label = tk.Label(result_text_label_container, text="Kết quả sẽ hiển thị ở đây",
                             font=("Arial", 11), wraplength=1000, justify=tk.LEFT,
                             anchor="nw", height=3)
result_text_label.pack(fill=tk.X)

def on_closing():
    if webcam_running:
        stop_webcam()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_closing)
root.mainloop()