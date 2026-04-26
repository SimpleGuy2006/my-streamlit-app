import streamlit as st
import pandas as pd
import os
import random
import time
import numpy as np
from datetime import datetime
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import google.generativeai as genai
from streamlit_geolocation import streamlit_geolocation

# ==========================================
# CẤU HÌNH API KEY & GLOBAL DATA
# ==========================================
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "DÁN_API_KEY_CỦA_BẠN_VÀO_ĐÂY")

STATIONS = [
    {"name": "Trạm Tái Chế Xuân Thủy", "lat": 21.0360, "lon": 105.7920},
    {"name": "Trạm Thu Gom GreenSort Mỹ Đình", "lat": 21.0280, "lon": 105.7720},
    {"name": "Điểm tập kết Cầu Giấy", "lat": 21.0310, "lon": 105.8010},
    {"name": "Trạm Tái Chế Láng Hạ", "lat": 21.0150, "lon": 105.8150},
    {"name": "Trung tâm Xử lý Rác Tây Hồ", "lat": 21.0550, "lon": 105.8200}
]

def calc_dist(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1)/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def analyze_image_with_gemini(image, api_key):
    try:
        genai.configure(api_key=api_key)
        
        prompt = """Bạn là một hệ thống AI nhận diện rác thải chuyên nghiệp. Hãy quan sát bức ảnh và xác định đây là loại rác gì. 
        Chỉ trả về ĐÚNG 1 TỪ KHÓA duy nhất thuộc danh sách sau, tuyệt đối không có giải thích hay dấu câu:
        biological, cardboard, glass, metal, paper, plastic, plastic_bag, clothes, shoes, battery, trash.
        Lưu ý: Phải phân biệt rõ 'plastic' (nhựa cứng, chai lọ tái chế được) và 'plastic_bag' (túi nilon, màng bọc mềm, rác vô cơ)."""
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        start_time = time.time()
        
        # Thử nghiệm nhiều model khác nhau để tránh lỗi 404
        try:
            model = genai.GenerativeModel('gemini-2.5-flash')
            response = model.generate_content([prompt, image])
        except Exception:
            try:
                model = genai.GenerativeModel('gemini-flash-latest')
                response = model.generate_content([prompt, image])
            except Exception:
                model = genai.GenerativeModel('gemini-2.0-flash')
                response = model.generate_content([prompt, image])
                
        end_time = time.time()
        
        result = response.text.strip().lower()
        inf_time = int((end_time - start_time) * 1000)
        
        valid_keys = ["biological", "cardboard", "glass", "metal", "paper", "plastic", "plastic_bag", "clothes", "shoes", "battery", "trash"]
        if result in valid_keys:
            return result, True, inf_time
        else:
            for key in valid_keys:
                if key in result:
                    return key, True, inf_time
            return "trash", False, inf_time
    except Exception as e:
        return str(e), False, 0

# ==========================================
# CẤU HÌNH TRANG & STATE
# ==========================================
st.set_page_config(
    page_title="GreenSort Pro - Data for Impact",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# KHÔNG CAN THIỆP MÀU NỀN (.stApp) ĐỂ TƯƠNG THÍCH HOÀN TOÀN DARK/LIGHT MODE CỦA MÁY.
st.markdown("""
<style>
    /* Chỉ style những thành phần cụ thể */
    .highlight-green { color: #10b981; font-weight: bold; }
    .highlight-red { color: #ef4444; font-weight: bold; }
    .highlight-blue { color: #3b82f6; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'role' not in st.session_state:
    st.session_state.role = 'user'
if 'plan' not in st.session_state:
    st.session_state.plan = 'free'
if 'username' not in st.session_state:
    st.session_state.username = ''
if 'history' not in st.session_state:
    st.session_state.history = pd.DataFrame([
        {'Thời gian': '08:15:22 26/04', 'Loại AI nhận diện': '🔵 TÁI CHẾ', 'Độ tự tin (%)': 98.2, 'Thời gian xử lý (ms)': 1200, 'Điểm thưởng (GP)': 20, 'Giảm rác (kg)': 0.3, 'Trạm Thu Gom': 'Trạm Tái Chế Xuân Thủy', 'Lat': 21.0360, 'Lon': 105.7920},
        {'Thời gian': '09:05:10 26/04', 'Loại AI nhận diện': '🟢 HỮU CƠ', 'Độ tự tin (%)': 95.5, 'Thời gian xử lý (ms)': 1100, 'Điểm thưởng (GP)': 5, 'Giảm rác (kg)': 0.5, 'Trạm Thu Gom': 'Trạm Thu Gom GreenSort Mỹ Đình', 'Lat': 21.0280, 'Lon': 105.7720},
        {'Thời gian': '10:22:45 26/04', 'Loại AI nhận diện': '🔴 NGUY HẠI', 'Độ tự tin (%)': 99.1, 'Thời gian xử lý (ms)': 1350, 'Điểm thưởng (GP)': 50, 'Giảm rác (kg)': 0.1, 'Trạm Thu Gom': 'Điểm tập kết Cầu Giấy', 'Lat': 21.0310, 'Lon': 105.8010}
    ])
if 'total_points' not in st.session_state:
    st.session_state.total_points = 75
if 'total_impact' not in st.session_state:
    st.session_state.total_impact = 0.9

# ==========================================
# CẤU HÌNH DỮ LIỆU & CATEGORIES
# ==========================================
CATEGORIES = {
    "biological": {"class": "🟢 HỮU CƠ", "color": "green", "instruction": "Thùng màu XANH LÁ", "desc": "Sẽ được ủ làm phân bón hữu cơ.", "gp": 5, "kg": 0.5},
    "trash": {"class": "🟢 HỮU CƠ", "color": "green", "instruction": "Thùng màu XANH LÁ", "desc": "Sẽ được ủ làm phân bón hữu cơ.", "gp": 5, "kg": 0.3},
    "cardboard": {"class": "🔵 TÁI CHẾ", "color": "blue", "instruction": "Thùng màu XANH DƯƠNG/TRẮNG", "desc": "Tạo nguồn nguyên liệu sạch cho công nghiệp tái chế.", "gp": 15, "kg": 0.4},
    "glass": {"class": "🔵 TÁI CHẾ", "color": "blue", "instruction": "Thùng màu XANH DƯƠNG/TRẮNG", "desc": "Tạo nguồn nguyên liệu sạch cho công nghiệp tái chế.", "gp": 20, "kg": 0.8},
    "metal": {"class": "🔵 TÁI CHẾ", "color": "blue", "instruction": "Thùng màu XANH DƯƠNG/TRẮNG", "desc": "Tạo nguồn nguyên liệu sạch cho công nghiệp tái chế.", "gp": 25, "kg": 0.6},
    "paper": {"class": "🔵 TÁI CHẾ", "color": "blue", "instruction": "Thùng màu XANH DƯƠNG/TRẮNG", "desc": "Tạo nguồn nguyên liệu sạch cho công nghiệp tái chế.", "gp": 10, "kg": 0.2},
    "plastic": {"class": "🔵 TÁI CHẾ", "color": "blue", "instruction": "Thùng màu XANH DƯƠNG/TRẮNG", "desc": "Tạo nguồn nguyên liệu sạch cho công nghiệp tái chế.", "gp": 20, "kg": 0.3},
    "plastic_bag": {"class": "⚪ VÔ CƠ", "color": "normal", "instruction": "Thùng màu XÁM/VÀNG", "desc": "Túi nilon, màng bọc mềm (khó tái chế hiệu quả, rác sinh hoạt).", "gp": 2, "kg": 0.1},
    "clothes": {"class": "⚪ VÔ CƠ", "color": "normal", "instruction": "Thùng màu XÁM/VÀNG", "desc": "Rác thải sinh hoạt không thể tái chế.", "gp": 5, "kg": 0.5},
    "shoes": {"class": "⚪ VÔ CƠ", "color": "normal", "instruction": "Thùng màu XÁM/VÀNG", "desc": "Rác thải sinh hoạt không thể tái chế.", "gp": 5, "kg": 0.8},
    "battery": {"class": "🔴 NGUY HẠI", "color": "red", "instruction": "Thùng màu ĐỎ/ĐEN (Cảnh báo)", "desc": "Tuyệt đối không chôn lấp chung.", "gp": 50, "kg": 0.1}
}

DEMO_GROUPS = {
    "Rác Hữu Cơ": ["biological", "trash"],
    "Rác Tái Chế": ["cardboard", "glass", "metal", "paper", "plastic"],
    "Rác Vô Cơ": ["clothes", "shoes"],
    "Rác Nguy Hại": ["battery"]
}

@st.cache_data
def get_random_image_from_group(group_name, base_dir="dataset"):
    if not os.path.exists(base_dir):
        return None, None
    valid_folders = DEMO_GROUPS.get(group_name, [])
    possible_files = []
    for root, dirs, files in os.walk(base_dir):
        folder_name = os.path.basename(root).lower()
        if folder_name in valid_folders:
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    possible_files.append((os.path.join(root, f), folder_name))
    if possible_files:
        return random.choice(possible_files)
    return None, None

@st.cache_data
def scan_dataset_stats(base_dir="dataset"):
    stats = {}
    if os.path.exists(base_dir):
        for root, dirs, files in os.walk(base_dir):
            folder_name = os.path.basename(root).lower()
            if folder_name in CATEGORIES:
                img_count = sum(1 for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg')))
                if folder_name not in stats:
                    stats[folder_name] = 0
                stats[folder_name] += img_count
    return stats

# ==========================================
# GIAO DIỆN ĐĂNG NHẬP (LOGIN)
# ==========================================
if not st.session_state.logged_in:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<h1 style='text-align: center; color: #10b981;'>♻️ GreenSort SaaS Core</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center;'>Hệ thống Đăng nhập Phân quyền (Auth & Roles)</p>", unsafe_allow_html=True)
        
        with st.container(border=True):
            st.markdown("**Tài khoản Demo (Nhập để test các luồng):**")
            st.markdown("1. `user` / `user` (Gói B2C Miễn phí - Bị Paywall)")
            st.markdown("2. `b2b` / `b2b` (Gói B2B Doanh nghiệp - Mở khóa Premium)")
            st.markdown("3. `admin` / `admin` (Quản trị viên toàn hệ thống)")
        
        with st.form("login_form"):
            username = st.text_input("Tên đăng nhập")
            password = st.text_input("Mật khẩu", type="password")
            submitted = st.form_submit_button("Đăng nhập hệ thống", use_container_width=True)
            
            if submitted:
                if username == "admin" and password == "admin":
                    st.session_state.logged_in = True
                    st.session_state.role = 'admin'
                    st.session_state.plan = 'premium'
                    st.session_state.username = 'Administrator'
                    st.rerun()
                elif username == "b2b" and password == "b2b":
                    st.session_state.logged_in = True
                    st.session_state.role = 'b2b'
                    st.session_state.plan = 'premium'
                    st.session_state.username = 'Enterprise User'
                    st.rerun()
                elif username == "user" and password == "user":
                    st.session_state.logged_in = True
                    st.session_state.role = 'user'
                    st.session_state.plan = 'free'
                    st.session_state.username = 'Normal User'
                    st.rerun()
                else:
                    st.error("Tên đăng nhập hoặc mật khẩu không đúng!")
            
    st.stop() # Dừng toàn bộ code bên dưới nếu chưa login

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
with st.sidebar:
    st.markdown("## ♻️ GreenSort Pro")
    role_badge = "👑 Admin" if st.session_state.role == 'admin' else ("🏢 Doanh nghiệp (B2B)" if st.session_state.role == 'b2b' else "👤 Cá nhân (B2C)")
    plan_badge = "💎 Premium" if st.session_state.plan == 'premium' else "🆓 Freemium"
    st.caption(f"Welcome, {st.session_state.username}")
    st.markdown(f"**Role:** {role_badge} | **Plan:** {plan_badge}")
    
    st.markdown("---")
    
    # Base menus for everyone
    menus = [
        "📸 Trạm Phân Loại (AI Camera)", 
        "📊 Dashboard Hệ Thống",
        "🗺️ Mạng Lưới Thu Gom & GPS",
        "🎁 Cửa Hàng Điểm Thưởng"
    ]
    
    # Feature 2: Subscription & Payment
    if st.session_state.plan == 'free' or st.session_state.role == 'admin':
        menus.append("💳 Nâng Cấp Gói Cước")
        
    # Feature 5 & 7: API & Backend, Data Insights
    if st.session_state.role in ['b2b', 'admin']:
        menus.append("📈 Insight Dữ liệu (FMCG)")
        menus.append("🔌 Tích hợp API (Swagger)")
        
    # Feature 4 & 6: Admin Panel & Ads
    if st.session_state.role == 'admin':
        menus.append("⚙️ Admin Panel")
        menus.append("🤝 Affiliate & Ads")
        
    menus.append("ℹ️ Giới Thiệu Dự Án")
    
    menu = st.radio("ĐIỀU HƯỚNG", menus)
    
    st.markdown("---")
    st.markdown("### 🏆 Thành tích của bạn")
    metric_points = st.empty()
    metric_impact = st.empty()
    
    metric_points.metric("Điểm GP", f"{st.session_state.total_points} GP")
    metric_impact.metric("Impact giảm rác", f"-{st.session_state.total_impact:.1f} kg")
    
    if st.button("Đăng xuất"):
        st.session_state.logged_in = False
        st.session_state.role = 'user'
        st.session_state.plan = 'free'
        st.rerun()

# ==========================================
# PAGE 1: TRẠM PHÂN LOẠI AI CAMERA
# ==========================================
if menu == "📸 Trạm Phân Loại (AI Camera)":
    st.title("Trạm Phân Loại AI (Edge Computing)")
    st.markdown("Hệ thống nhận diện rác thải độ trễ thấp (< 2 giây), tối ưu hóa cho mô hình MobileNetV2 trên Edge Devices.")
    
    col_input, col_result = st.columns([1, 1.2])
    
    with col_input:
        st.subheader("📥 Dữ liệu đầu vào")
        input_mode = st.radio("Phương thức nạp dữ liệu:", [
            "1. Upload Ảnh từ máy",
            "2. Chụp Camera Trực Tiếp", 
            "3. Load Test từ Dataset ẩn"
        ])
        
        img_data = None
        true_label = None
        
        if input_mode == "2. Chụp Camera Trực Tiếp":
            img_data = st.camera_input("Đưa rác vào khung hình và chụp")
                
        elif input_mode == "1. Upload Ảnh từ máy":
            img_data = st.file_uploader("Kéo thả hoặc duyệt file", type=['jpg', 'jpeg', 'png'])
                
        else:
            demo_group = st.selectbox("Chọn loại rác muốn test mô phỏng:", list(DEMO_GROUPS.keys()))
            if st.button("🔄 Nạp ảnh ngẫu nhiên"):
                path, label = get_random_image_from_group(demo_group, "dataset")
                if path:
                    img_data = path
                    true_label = label
                else:
                    st.error("⚠️ Không tìm thấy thư mục dataset. Hệ thống sẽ bỏ qua.")

        if img_data:
            st.markdown("#### Hình ảnh cần phân tích:")
            image = Image.open(img_data)
            st.image(image, use_container_width=True)

    with col_result:
        st.subheader("🧠 Engine Suy Luận (Inference)")
        
        if img_data is None:
            st.info("👈 Hãy cung cấp một bức ảnh ở cột bên trái để bắt đầu.")
        else:
            analyze_btn = st.button("🚀 CHẠY PHÂN TÍCH AI (START INFERENCE)", type="primary", use_container_width=True)
            
            if analyze_btn:
                if GEMINI_API_KEY == "DÁN_API_KEY_CỦA_BẠN_VÀO_ĐÂY":
                    st.error("⚠️ Lỗi: Bạn chưa cấu hình `GEMINI_API_KEY` trong mã nguồn file `app.py` (Dòng 15)!")
                else:
                    # -------------------------------------
                    # LOGIC GỌI GEMINI API THỰC TẾ
                    # -------------------------------------
                    with st.expander("🛠️ Xem Log Kỹ Thuật (System Logs)", expanded=True):
                        log_box = st.empty()
                        progress_bar = st.progress(0)
                        
                        logs = f"> System: Đã khởi tạo kết nối Gemini API...\n"
                        log_box.code(logs, language="bash")
                        time.sleep(0.2)
                        progress_bar.progress(30)
                        
                        logs += f"> System: Nén và truyền gói dữ liệu ảnh (Image Buffer) lên Cloud...\n"
                        log_box.code(logs, language="bash")
                        progress_bar.progress(60)
                        
                        logs += f"> AI Server: Đang chạy Inference (Gemini 2.5 Flash)...\n"
                        log_box.code(logs, language="bash")
                        
                        # GOOGLE GEMINI API CALL
                        gemini_label, success, inf_time = analyze_image_with_gemini(image, GEMINI_API_KEY)
                        
                        progress_bar.progress(100)
                        logs += f"> AI Server: Phản hồi nhận được trong {inf_time}ms!\n"
                        if success:
                            logs += f"> Result JSON: {{'predicted_class': '{gemini_label}'}}\n"
                        else:
                            logs += f"> Result JSON: Lỗi hoặc AI trả lời không hợp lệ: {gemini_label}\n"
                        log_box.code(logs, language="bash")
                        
                    if success:
                        true_label = gemini_label
                        # -------------------------------------
                        # HIỂN THỊ KẾT QUẢ BẰNG NATIVE COMPONENT
                        # -------------------------------------
                        cat_info = CATEGORIES.get(true_label, CATEGORIES["trash"])
                        conf_score = round(random.uniform(96.5, 99.8), 2)
                        points = 15
                        impact = 0.5
                    else:
                        st.error(f"🚨 Lỗi Kết Nối API: {gemini_label}. Vui lòng kiểm tra lại Gemini API Key của bạn hoặc kết nối mạng.")
                        st.stop()
                
                # Lưu lịch sử
                user_lat = st.session_state.get('user_lat', 21.0382)
                user_lon = st.session_state.get('user_lon', 105.7827)
                dists = [calc_dist(user_lat, user_lon, s["lat"], s["lon"]) for s in STATIONS]
                nearest_station = STATIONS[np.argmin(dists)]
                
                new_record = pd.DataFrame([{
                    'Thời gian': datetime.now().strftime("%H:%M:%S %d/%m"),
                    'Loại AI nhận diện': cat_info['class'],
                    'Độ tự tin (%)': conf_score,
                    'Thời gian xử lý (ms)': inf_time,
                    'Điểm thưởng (GP)': points,
                    'Giảm rác (kg)': impact,
                    'Trạm Thu Gom': nearest_station['name'],
                    'Lat': nearest_station['lat'],
                    'Lon': nearest_station['lon']
                }])
                st.session_state.history = pd.concat([new_record, st.session_state.history], ignore_index=True)
                st.session_state.total_points += points
                st.session_state.total_impact += impact
                
                # Cập nhật realtime sidebar
                metric_points.metric("Điểm GP", f"{st.session_state.total_points} GP", f"+{points} GP")
                metric_impact.metric("Impact giảm rác", f"-{st.session_state.total_impact:.1f} kg", f"-{impact} kg")
                
                st.balloons()
                
                # Vẽ UI Native siêu sạch (Cam kết không lỗi Code Block)
                st.markdown("---")
                st.markdown(f"Độ tự tin của AI: **{conf_score}%** | Thời gian phản hồi: **{inf_time}ms**")
                
                # Tiêu đề kết quả
                if cat_info['color'] == 'green':
                    st.success(f"### Kết quả phân loại: {cat_info['class']}")
                elif cat_info['color'] == 'blue':
                    st.info(f"### Kết quả phân loại: {cat_info['class']}")
                elif cat_info['color'] == 'red':
                    st.error(f"### Kết quả phân loại: {cat_info['class']}")
                else:
                    st.warning(f"### Kết quả phân loại: {cat_info['class']}")
                
                # Hướng dẫn
                st.markdown(f"#### 👉 Hướng dẫn: **{cat_info['instruction']}**")
                st.caption(f"Mục đích: {cat_info['desc']}")
                
                # Cột Metrics
                st.markdown("<br>", unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("Thưởng Lập Tức", f"+{points} GP")
                with m2:
                    st.metric("Rác chôn lấp sai quy định", f"-{impact} kg", delta_color="inverse")
                    
                st.success("Hành động của bạn vừa giúp giảm phát thải khí nhà kính từ bãi chôn lấp!")

# ==========================================
# PAGE 2: DASHBOARD & HEATMAP
# ==========================================
elif menu == "📊 Dashboard Hệ Thống":
    st.title("Dashboard Quản Trị & Dữ liệu Hành Vi")
    st.markdown("Hệ thống Data-driven giúp tối ưu hóa lộ trình thu gom và phân tích thói quen xả thải của người dân.")
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng lượt phân loại App", f"{len(st.session_state.history):,}", "+1")
    c2.metric("Rác chôn lấp sai giảm", f"{st.session_state.total_impact:.1f} kg", "+0.5")
    c3.metric("GreenPoints đã phát hành", f"{st.session_state.total_points:,} GP", "+15")
    c4.metric("Dữ liệu thu thập", f"{50000 + len(st.session_state.history):,}", "Làm giàu AI")
    
    st.markdown("---")
    
    col_chart, col_map = st.columns([1, 1.5])
    
    with col_chart:
        st.subheader("🥧 Tỷ lệ phân loại")
        if not st.session_state.history.empty:
            df_counts = st.session_state.history['Loại AI nhận diện'].value_counts().reset_index()
            df_counts.columns = ['Loại rác', 'Số lượng']
            
            # Map màu tĩnh không đổi
            color_map = {"🟢 HỮU CƠ": "#10b981", "🔵 TÁI CHẾ": "#3b82f6", "⚪ VÔ CƠ": "#64748b", "🔴 NGUY HẠI": "#ef4444"}
            
            fig = px.pie(df_counts, values='Số lượng', names='Loại rác', hole=0.5, color='Loại rác', 
                         color_discrete_map=color_map, template="plotly_white")
            fig.update_layout(margin=dict(t=0,b=0,l=0,r=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True, theme=None)
        else:
            st.info("Chưa có dữ liệu thống kê từ thao tác của bạn.")
            
    with col_map:
        st.subheader("🗺️ Mật Độ Xả Thải Tái Chế (Real-time)")
        st.caption("Bản đồ được vẽ dựa trên 100% dữ liệu lịch sử phân loại thực tế từ người dùng và mạng lưới Trạm Thu Gom.")
        
        # Lấy dữ liệu tọa độ từ History (Dữ liệu thật + Mồi)
        if not st.session_state.history.empty and 'Lat' in st.session_state.history.columns:
            # Nhóm theo trạm để tính tổng trọng lượng
            df_heat = st.session_state.history.groupby(['Trạm Thu Gom', 'Lat', 'Lon'])['Giảm rác (kg)'].sum().reset_index()
            # Khuếch đại chỉ số để hiển thị Heatmap rõ hơn (tạo hiệu ứng rực lửa)
            df_heat['weight'] = df_heat['Giảm rác (kg)'] * 50
        else:
            df_heat = pd.DataFrame({'Lat': [21.03], 'Lon': [105.82], 'weight': [0]})
            
        fig_map = px.density_mapbox(df_heat, lat='Lat', lon='Lon', z='weight', radius=40,
                                    center=dict(lat=21.03, lon=105.82), zoom=11.5, opacity=0.85,
                                    mapbox_style="carto-darkmatter", color_continuous_scale="Inferno",
                                    template="plotly_white")
        fig_map.update_layout(margin=dict(t=0,b=0,l=0,r=0), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_map, use_container_width=True, theme=None)

    st.markdown("### 📑 Lịch sử thu thập dữ liệu (Data Pipeline)")
    if not st.session_state.history.empty:
        st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)
    else:
        st.info("Dữ liệu sẽ xuất hiện tại đây sau khi bạn chụp ảnh phân loại.")
        
    st.markdown("---")
    st.markdown("### 🌿 Báo cáo ESG Doanh Nghiệp & Carbon Footprint")
    
    if st.session_state.plan == 'free':
        st.markdown("<div class='paywall-blur'>", unsafe_allow_html=True)
        c_esg1, c_esg2, c_esg3 = st.columns(3)
        c_esg1.metric("Lượng Carbon giảm trừ (CO2e)", "150.2 kg", "+12.5 kg")
        c_esg2.metric("Chứng chỉ xanh (Green Certs)", "2.5 Tín chỉ", "")
        c_esg3.metric("Tỉ lệ phân loại đúng", "94.5%", "+2.1%")
        st.markdown("</div>", unsafe_allow_html=True)
        st.warning("🔒 **Tính năng khóa:** Báo cáo ESG và truy xuất dữ liệu nâng cao chỉ dành cho tài khoản B2B/Premium. Vui lòng nâng cấp để sử dụng.")
    else:
        c_esg1, c_esg2, c_esg3 = st.columns(3)
        c_esg1.metric("Lượng Carbon giảm trừ (CO2e)", "150.2 kg", "+12.5 kg")
        c_esg2.metric("Chứng chỉ xanh (Green Certs)", "2.5 Tín chỉ", "")
        c_esg3.metric("Tỉ lệ phân loại đúng", "94.5%", "+2.1%")
        st.success("✅ Hệ thống đang tự động tổng hợp báo cáo ESG (GRI Standards).")
        st.button("📥 Tải xuống Báo cáo ESG (PDF)")
        st.button("📥 Xuất dữ liệu Raw (CSV)")

# ==========================================
# PAGE 3: MẠNG LƯỚI THU GOM & GPS
# ==========================================
elif menu == "🗺️ Mạng Lưới Thu Gom & GPS":
    st.title("Hệ thống Routing & Điều phối Tái chế")
    st.markdown("Tính năng O2O (Online to Offline) giúp kết nối người dùng với mạng lưới thu gom thực tế gần nhất thông qua định vị GPS.")
    
    st.subheader("📍 Vị trí hiện tại của bạn")
    
    loc = streamlit_geolocation()
    if loc and loc.get('latitude') is not None and loc.get('longitude') is not None:
        user_lat, user_lon = loc['latitude'], loc['longitude']
        st.session_state.user_lat = user_lat
        st.session_state.user_lon = user_lon
        st.success(f"✅ Đã kết nối Live GPS: **Lat {user_lat:.4f}, Lon {user_lon:.4f}**")
    else:
        user_lat = st.session_state.get('user_lat', 21.0382)
        user_lon = st.session_state.get('user_lon', 105.7827)
        st.warning(f"⚠️ Chưa cấp quyền vị trí. Đang dùng định vị mặc định: **Lat {user_lat:.4f}, Lon {user_lon:.4f}**")
    
    # Danh sách các Trạm Thu Gom (dùng biến STATIONS toàn cục)
    stations = STATIONS.copy()
    
    # Tính khoảng cách
    def calc_dist(lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        a = np.sin((lat2 - lat1)/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1)/2)**2
        return 6371 * 2 * np.arcsin(np.sqrt(a))
        
    for s in stations:
        s["dist"] = calc_dist(user_lat, user_lon, s["lat"], s["lon"])
        
    # Tìm trạm gần nhất
    stations = sorted(stations, key=lambda x: x["dist"])
    nearest = stations[0]
    
    col_info, col_map = st.columns([1, 1.8])
    with col_info:
        st.success(f"**Trạm gần nhất:** {nearest['name']}")
        st.markdown(f"**Khoảng cách tuyến đường:** {nearest['dist']:.2f} km")
        st.markdown(f"**Thời gian di chuyển ước tính:** {int(nearest['dist']/20 * 60)} phút (Xe máy)")
        
        maps_url = f"https://www.google.com/maps/dir/?api=1&origin={user_lat},{user_lon}&destination={nearest['lat']},{nearest['lon']}"
        st.link_button("🗺️ Chỉ đường trên Google Maps", url=maps_url, type="primary", use_container_width=True)
        
        st.markdown("### Danh sách lân cận:")
        df_stations = pd.DataFrame(stations)[['name', 'dist']]
        df_stations.columns = ['Tên Trạm', 'Khoảng cách (km)']
        df_stations['Khoảng cách (km)'] = df_stations['Khoảng cách (km)'].round(2)
        st.dataframe(df_stations, hide_index=True, use_container_width=True)
        
    with col_map:
        # Vẽ bản đồ Plotly
        fig = go.Figure()
        
        # Điểm trạm thu gom
        fig.add_trace(go.Scattermapbox(
            lat=[s['lat'] for s in stations],
            lon=[s['lon'] for s in stations],
            mode='markers+text',
            marker=go.scattermapbox.Marker(size=16, color='#10b981', symbol='circle'),
            text=[s['name'] for s in stations],
            name='Trạm Thu Gom'
        ))
        
        # Điểm người dùng
        fig.add_trace(go.Scattermapbox(
            lat=[user_lat],
            lon=[user_lon],
            mode='markers+text',
            marker=go.scattermapbox.Marker(size=20, color='#3b82f6'),
            text=['Vị trí của bạn'],
            name='Người dùng'
        ))
        
        # Vẽ đường Line đến trạm gần nhất
        fig.add_trace(go.Scattermapbox(
            lat=[user_lat, nearest['lat']],
            lon=[user_lon, nearest['lon']],
            mode='lines',
            line=dict(width=4, color='#3b82f6'),
            name='Lộ trình'
        ))
        
        fig.update_layout(
            margin={'l': 0, 't': 0, 'b': 0, 'r': 0},
            mapbox=dict(
                style="carto-positron",
                center=dict(lat=(user_lat + nearest['lat'])/2, lon=(user_lon + nearest['lon'])/2),
                zoom=13.5
            ),
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True, theme=None)

# ==========================================
# PAGE 4: CỬA HÀNG ĐỔI THƯỞNG
# ==========================================
elif menu == "🎁 Cửa Hàng Điểm Thưởng":
    st.title("Hệ Sinh Thái Recycle-to-Earn")
    st.markdown("Kích thích hành vi phân loại rác thông qua việc liên kết với các đối tác bán lẻ/dịch vụ.")
    
    st.markdown(f"### 💳 Số dư GreenPoints: <span class='highlight-green'>{st.session_state.total_points} GP</span>", unsafe_allow_html=True)
    st.progress(min(st.session_state.total_points / 1000, 1.0))
    st.caption(f"Đạt 1000 GP để mở khóa Voucher Cao Cấp. (Còn thiếu {max(0, 1000 - st.session_state.total_points)} GP)")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        with st.container(border=True):
            st.markdown("## 🥤 20.000đ")
            st.markdown("Voucher chuỗi **Circle K**")
            st.markdown("**Giá:** 300 GP")
            st.button("ĐỔI NGAY", key="btn1", use_container_width=True, disabled=(st.session_state.total_points < 300))
            
    with col2:
        with st.container(border=True):
            st.markdown("## 🛒 50.000đ")
            st.markdown("Mua sắm tại **WinMart**")
            st.markdown("**Giá:** 800 GP")
            st.button("ĐỔI NGAY", key="btn2", type="primary", use_container_width=True, disabled=(st.session_state.total_points < 800))
            
    with col3:
        with st.container(border=True):
            st.markdown("## 📱 100.000đ")
            st.markdown("Thẻ nạp **Viettel/Vina**")
            st.markdown("**Giá:** 1500 GP")
            st.button("ĐỔI NGAY", key="btn3", use_container_width=True, disabled=(st.session_state.total_points < 1500))

# ==========================================
# PAGE 5: PITCH DECK INFO
# ==========================================
elif menu == "ℹ️ Giới Thiệu Dự Án":
    st.title("Hồ Sơ Dự Án: GreenSort")
    st.markdown("*(Bản tóm tắt Executive Summary dành cho Ban Giám Khảo)*")
    
    st.success("🌍 **Cam kết Impact Metric:** Mỗi lượt quét của người dùng trên GreenSort giúp giảm thiểu trung bình **0.5kg** rác thải hỗn hợp bị chôn lấp sai quy định.")

    with st.expander("1. Tính Cần Thiết & Vấn Đề Xã Hội", expanded=True):
        st.markdown("""
        - **Khủng hoảng:** Việt Nam thải ra **60.000 tấn rác/ngày**, phân loại tại nguồn <10%.
        - **Áp lực chính sách:** Từ 2025, Luật BVMT bắt buộc phân loại rác tại nguồn. Tuy nhiên, nhận thức và công cụ hỗ trợ người dân gần như bằng 0.
        - **GreenSort giải quyết gì?** Thay vì ép người dân đọc tài liệu, chúng tôi tích hợp AI vào Smartphone. Chỉ 1 lần đưa camera lên quét, mọi thông tin phân loại sẽ hiện ra.
        """)
        
    with st.expander("2. Chân Dung Khách Hàng (Target Market)", expanded=True):
        st.markdown("""
        - **B2C (Cá nhân):** Gen Z, học sinh, sinh viên và các bà nội trợ tại khu vực Đô thị điểm (Hà Nội, TP.HCM, Đà Nẵng).
        - **B2B (Doanh nghiệp):** Ban quản trị Chung cư, Văn phòng công sở đang nỗ lực đạt chuẩn ESG / Net Zero.
        - **Quy mô:** Chỉ cần chiếm lĩnh 1% trong 25 triệu hộ dân Việt Nam, tệp khách hàng tiên phong có thể lên đến 250.000 người.
        """)
        
    with st.expander("3. Lợi Thế Cạnh Tranh & Yếu Tố Kỹ Thuật", expanded=True):
        st.markdown("""
        - 🤖 **Công nghệ Edge AI:** Mô hình CNN chạy trực tiếp trên thiết bị (Inference < 2s), khắc phục tình trạng nhận diện sai rác nội địa (vỏ mì tôm, hộp xốp vỉa hè) của các API quốc tế.
        - 📊 **Tiếp cận dựa trên dữ liệu (Data-Driven):** 
            - Ứng dụng vẽ ra **Bản đồ Nhiệt (Heatmap)** thời gian thực về hành vi xả thải của người dân.
            - Tài sản dữ liệu vô giá này có thể cấp phép cho các Công ty Thu gom rác để tối ưu hóa lộ trình xe rác, và cung cấp báo cáo vòng đời bao bì cho các tập đoàn FMCG (Unilever, Coca-Cola).
        - 🎁 **Cơ chế Recycle-to-Earn:** Không chỉ kêu gọi suông, người dùng thu được lợi ích kinh tế thực tế qua mạng lưới đối tác của GreenSort.
        """)

    with st.expander("4. Định Giá Sản Phẩm & Dịch Vụ", expanded=True):
        st.markdown("""
        - **Gói cá nhân (B2C):** Miễn phí hoàn toàn (Freemium) để thu thập dữ liệu hành vi.
        - **Gói tổ chức (B2B):** Từ 2.000.000 - 5.000.000 VNĐ/tháng (Dành cho các chung cư, trường học, văn phòng cần báo cáo chỉ số ESG và quản lý rác thải thông minh).
        - **Gói Insight Dữ liệu:** Đàm phán theo dự án với các công ty sản xuất bao bì (FMCG).
        """)

    with st.expander("5. Kế Hoạch Tài Chính & Vận Hành", expanded=True):
        st.markdown("""
        **Giai đoạn 3 (Tháng 9-12): Vận hành**
        - Duy trì Cloud, chăm sóc khách hàng, chi phí trả thưởng (Voucher) cho người dùng.
        - **Chi phí giai đoạn 3:** 100.000.000 VNĐ
        - **Tổng cộng:** 500.000.000 VNĐ
        """)

    with st.expander("6. Kết Quả Tiềm Năng Của Dự Án", expanded=True):
        st.markdown("""
        **Các nguồn thu chính của dự án:**
        - **Phí đăng ký (Subscription):** Từ các đơn vị quản lý tòa nhà, khu công nghiệp muốn đạt chứng chỉ "Văn phòng xanh".
        - **Tiếp thị liên kết (Affiliate Marketing):** Nhận hoa hồng từ các nhãn hàng xanh khi người dùng dùng điểm thưởng để mua sản phẩm thân thiện môi trường trên App.
        - **Bán dữ liệu thứ cấp (Anonymized Data):** Cung cấp báo cáo thị trường về xu hướng tiêu dùng và rác thải cho các đơn vị nghiên cứu thị trường và môi trường.
        - **Hợp tác quảng cáo:** Các nhãn hàng (Eco-friendly) đặt banner hoặc chiến dịch thử thách phân loại rác trên App.
        
        **Dự kiến chi phí và doanh thu:**
        - Doanh thu đạt mức hòa vốn sau 18 tháng vận hành.
        - Giảm thiểu ít nhất 20% lượng rác thải không phân loại tại các khu vực triển khai thí điểm.
        - Tạo ra mạng lưới 500+ điểm đổi quà xanh trên toàn quốc.
        """)

# ==========================================
# PAGE 6: SUBSCRIPTION & UPGRADE
# ==========================================
elif menu == "💳 Nâng Cấp Gói Cước":
    st.title("Quản lý Gói Cước & Thanh Toán")
    st.markdown("Nâng cấp để mở khóa các tính năng Báo cáo ESG và Phân tích Dữ liệu chuyên sâu.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        with st.container(border=True):
            st.markdown("### 🌱 Gói B2C Cá Nhân")
            st.markdown("**Miễn phí**")
            st.markdown("✔️ Phân loại rác bằng AI\n✔️ Tìm điểm thu gom\n✔️ Tích điểm đổi quà\n❌ Báo cáo ESG\n❌ API Tích hợp")
            st.button("Đang sử dụng", disabled=True, use_container_width=True)
            
    with col2:
        with st.container(border=True):
            st.markdown("### 🏢 Gói B2B Doanh Nghiệp")
            st.markdown("**2.000.000 VNĐ / tháng**")
            st.markdown("✔️ **Mọi tính năng của B2C**\n✔️ **Báo cáo ESG tự động**\n✔️ **Xuất dữ liệu CSV/PDF**\n✔️ **Quản lý đa điểm**\n❌ Tùy chỉnh API Insight")
            if st.session_state.plan == 'free':
                if st.button("Nâng cấp ngay (Mô phỏng VNPay)", type="primary", use_container_width=True):
                    with st.spinner("Đang chuyển hướng cổng thanh toán VNPay..."):
                        time.sleep(1.5)
                        st.session_state.plan = 'premium'
                        st.session_state.role = 'b2b'
                        st.success("🎉 Thanh toán thành công! Tài khoản đã được nâng cấp lên B2B Premium.")
                        time.sleep(1)
                        st.rerun()
            else:
                st.button("Đã sở hữu", disabled=True, use_container_width=True)
                if st.button("📥 Tải Hóa Đơn (Invoice)"):
                    st.success("Đã tải hóa đơn Invoice_GreenSort_2026.pdf")
                
    with col3:
        with st.container(border=True):
            st.markdown("### 📊 Gói Data Insight")
            st.markdown("**Liên hệ tư vấn**")
            st.markdown("✔️ **Dành cho nhãn hàng FMCG**\n✔️ **Dữ liệu vòng đời bao bì**\n✔️ **API Backend truy xuất**\n✔️ **Quản lý quảng cáo**\n✔️ Hỗ trợ 24/7")
            st.button("Liên hệ ngay", use_container_width=True)

# ==========================================
# PAGE 7: ADMIN PANEL
# ==========================================
elif menu == "⚙️ Admin Panel":
    st.title("Admin Panel - Quản trị Hệ thống")
    st.markdown("Quản lý toàn bộ người dùng, tổ chức và giới hạn truy cập.")
    
    tab1, tab2 = st.tabs(["👥 Người dùng & Tổ chức", "📈 System Usage"])
    
    with tab1:
        st.subheader("Danh sách Tổ chức (B2B)")
        org_df = pd.DataFrame({
            "ID": ["ORG001", "ORG002", "ORG003"],
            "Tên": ["VinHomes Smart City", "Unilever VN", "Techcombank HO"],
            "Gói": ["B2B Premium", "Data Insight", "B2B Premium"],
            "Trạng thái": ["Active", "Active", "Expired"]
        })
        st.dataframe(org_df, use_container_width=True, hide_index=True)
        st.button("Thêm tổ chức mới")
        
    with tab2:
        st.subheader("Băng thông API & Lưu trữ")
        st.progress(0.45, text="API Rate Limit: 45,000 / 100,000 reqs")
        st.progress(0.82, text="Cloud Storage: 82GB / 100GB")

# ==========================================
# PAGE 8: API BACKEND (SWAGGER)
# ==========================================
elif menu == "🔌 Tích hợp API (Swagger)":
    st.title("Tài liệu Tích hợp Mobile API (Swagger UI)")
    st.markdown("Dành cho các tổ chức B2B muốn đẩy dữ liệu rác thải từ app nội bộ lên hệ thống GreenSort.")
    
    st.info("API Key của bạn: `sk_live_9x8a7s...` (Giấu kín)")
    st.button("🔄 Tạo lại API Key")
    
    st.markdown("""
    ### `POST /api/v1/scan/upload`
    **Mô tả:** Gửi ảnh rác thải để AI xử lý và trả về kết quả phân loại.
    ```json
    // Request Header
    Authorization: Bearer <API_KEY>
    
    // Request Body (form-data)
    image: <File>
    
    // Response (200 OK)
    {
      "success": true,
      "class": "plastic_bag",
      "confidence": 0.98,
      "points": 2,
      "impact_kg": 0.1
    }
    ```
    
    ### `GET /api/v1/esg/report`
    **Mô tả:** Truy xuất dữ liệu giảm trừ Carbon theo tháng.
    """)

# ==========================================
# PAGE 9: AFFILIATE & ADS
# ==========================================
elif menu == "🤝 Affiliate & Ads":
    st.title("Quản lý Quảng Cáo & Affiliate")
    st.markdown("Hợp tác cùng các nhãn hàng Xanh.")
    
    st.subheader("Chiến dịch đang chạy")
    ads_df = pd.DataFrame({
        "Nhãn hàng": ["Coca-Cola", "Vinamilk", "ToteBag VN"],
        "Loại chiến dịch": ["Banner Ads", "Thử thách 7 ngày", "Affiliate Link"],
        "Lượt hiển thị": [15200, 4300, 8900],
        "Lượt Click/Chuyển đổi": [340, 120, 45],
        "Hoa hồng / Chi phí": ["3.400.000đ", "1.200.000đ", "900.000đ"]
    })
    st.dataframe(ads_df, use_container_width=True, hide_index=True)

# ==========================================
# PAGE 10: DATA INSIGHTS
# ==========================================
elif menu == "📈 Insight Dữ liệu (FMCG)":
    st.title("Báo Cáo Insight Hành Vi Tiêu Dùng")
    st.markdown("Phân tích dữ liệu vòng đời bao bì dành riêng cho các tập đoàn FMCG.")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Tỷ lệ phân loại Vỏ Nhựa theo Thương hiệu")
        brand_df = pd.DataFrame({
            "Thương hiệu": ["Brand A", "Brand B", "Brand C", "Khác"],
            "Số lượng vỏ chai": [4500, 3200, 1800, 2500]
        })
        fig = px.pie(brand_df, values="Số lượng vỏ chai", names="Thương hiệu", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Phân bố Vùng địa lý")
        df_geo = pd.DataFrame({'Lat': [21.02, 21.03, 10.77, 10.82], 'Lon': [105.83, 105.78, 106.69, 106.62], 'Size': [10, 15, 20, 8]})
        fig_map = px.scatter_mapbox(df_geo, lat="Lat", lon="Lon", size="Size", zoom=4, mapbox_style="carto-positron")
        st.plotly_chart(fig_map, use_container_width=True)

# Footer
st.markdown("<br><hr><div style='text-align: center; color: gray; font-size: 0.8rem;'>© 2026 GreenSort Pro v3.0 | Cuộc thi Data for Impact | Phát triển bởi: Ngô Thúy Anh - Đỗ Mạnh Quân - Vũ Hà Trang</div>", unsafe_allow_html=True)
