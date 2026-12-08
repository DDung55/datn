"""mo_hinh_app.py – Lớp mô hình của ứng dụng: nạp Student KD, tiền xử lý ảnh và dự đoán.

Tách riêng khỏi phần giao diện (app.py) để dễ đọc và dễ kiểm thử.
Tiền xử lý dùng lại đúng doc_anh và tf_eval trong du_lieu.py như lúc huấn luyện và đánh giá.
"""
import io, os, time
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image, ImageOps
from torchvision import models
from du_lieu import doc_anh, tf_eval

THU_MUC = os.path.dirname(os.path.abspath(__file__))
TEP_MO_HINH = os.path.join(THU_MUC, "mo_hinh", "student_kd_trien_khai.pt")

NGUONG = 0.5                       # ngưỡng quyết định ác tính (giữ như khi đánh giá)
VUNG_KHONG_CHAC = (0.40, 0.60)     # xác suất ác tính trong khoảng này → "Không chắc chắn"
TY_LE_CHUAN = 700 / 460            # tỷ lệ khung ảnh BreakHis dùng khi huấn luyện
SAI_LECH_TY_LE = 0.05              # lệch quá 5% so với tỷ lệ chuẩn thì cảnh báo


def tat_tiet_kiem_dien():
    """Windows 11 có thể đưa tiến trình chạy nền vào chế độ tiết kiệm điện (chậm khoảng 3,5 lần).
    Hàm này chỉ tắt chế độ đó cho riêng tiến trình ứng dụng, không đổi cài đặt nào của Windows."""
    if os.name != "nt":
        return False
    try:
        import ctypes, ctypes.wintypes as wt

        class TrangThai(ctypes.Structure):
            _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]

        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
        k32.SetProcessInformation.restype = wt.BOOL
        tt = TrangThai(1, 0x1, 0x0)    # 4 = ProcessPowerThrottling; 0x1 = tốc độ thực thi; 0 = tắt tiết kiệm
        return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(tt), ctypes.sizeof(tt)))
    except Exception:
        return False


def so_cpu_duoc_cap(goc="/sys/fs/cgroup"):
    """Số CPU mà container được cấp theo cgroup (Linux trên cloud), hoặc None nếu không bị giới hạn.
    Container thường thấy toàn bộ nhân của máy chủ dù chỉ được cấp một phần CPU."""
    def doc(ten):
        with open(os.path.join(goc, ten)) as f:
            return f.read().split()
    try:                                               # cgroup v2: "quota period" hoặc "max period"
        quota, period = doc("cpu.max")[:2]
        return None if quota == "max" else max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    try:                                               # cgroup v1: quota = -1 nghĩa là không giới hạn
        quota, period = int(doc("cpu/cpu.cfs_quota_us")[0]), int(doc("cpu/cpu.cfs_period_us")[0])
        return None if quota <= 0 else max(1, quota // period)
    except (OSError, ValueError, IndexError):
        return None


def gioi_han_luong_torch():
    """Giảm số luồng PyTorch về đúng số CPU được cấp. Nếu để PyTorch mở luồng theo số nhân của máy chủ,
    các luồng phải chờ nhau: đo với giới hạn 1 vCPU, mỗi ảnh mất 0,567 s thay vì 0,029 s.
    Trên máy Windows không có cgroup nên không đổi gì (giữ nguyên điều kiện đo Bảng 3.10)."""
    n = so_cpu_duoc_cap()
    if n and n < torch.get_num_threads():
        torch.set_num_threads(n)


tat_tiet_kiem_dien()
gioi_han_luong_torch()


@st.cache_resource(show_spinner=False)
def nap_mo_hinh():
    """Nạp Student KD đúng một lần và dùng chung cho mọi lượt truy cập.
    Trả về (mô hình, thời gian nạp tính bằng giây)."""
    t0 = time.perf_counter()
    m = models.mobilenet_v2(weights=None)                 # chỉ tạo khung rỗng, không tải trọng số ImageNet
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    ck = torch.load(TEP_MO_HINH, map_location="cpu", weights_only=False)
    trong_so = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    m.load_state_dict(trong_so)
    m.eval()
    t_nap = time.perf_counter() - t0
    with torch.inference_mode():                          # chạy thử một lần để ảnh đầu tiên không bị chậm
        m(torch.zeros(1, 3, 224, 224))
    return m, t_nap


def phan_loai(p):
    """Xếp loại theo xác suất ác tính: 'ac', 'lanh' hoặc 'khong_chac'."""
    if VUNG_KHONG_CHAC[0] <= p <= VUNG_KHONG_CHAC[1]:
        return "khong_chac"
    return "ac" if p > VUNG_KHONG_CHAC[1] else "lanh"


def nghieng_ve(p):
    """Nhãn mô hình nghiêng về khi dùng ngưỡng 0,5."""
    return "Ác tính (Malignant)" if p >= NGUONG else "Lành tính (Benign)"


@torch.inference_mode()
def du_doan(du_lieu, mo_hinh):
    """Dự đoán một ảnh từ dữ liệu tệp (bytes).

    Thời gian xử lý tính trọn quy trình: đọc ảnh, tiền xử lý và suy luận (cùng cách đo ở Bảng 3.10).
    Trả về dict: p (xác suất ác tính), loai, ms, rong, cao, lech_ty_le, canh_bao (danh sách chuỗi).
    Ném ngoại lệ nếu tệp hỏng hoặc không phải ảnh.
    """
    t0 = time.perf_counter()
    with Image.open(io.BytesIO(du_lieu)) as im:
        rong, cao = im.size
    x = tf_eval(doc_anh(io.BytesIO(du_lieu))).unsqueeze(0)
    p = torch.softmax(mo_hinh(x), 1)[0, 1].item()        # lớp 1 = ác tính
    ms = (time.perf_counter() - t0) * 1000

    canh_bao = []
    if phan_loai(p) == "khong_chac":
        canh_bao.append("Kết quả không chắc chắn (xác suất ác tính 0,40–0,60), cần bác sĩ xem xét kỹ")
    lech_ty_le = abs(rong / cao - TY_LE_CHUAN) / TY_LE_CHUAN > SAI_LECH_TY_LE
    if lech_ty_le:
        canh_bao.append(f"Tỷ lệ khung {rong}×{cao} khác ảnh chuẩn 700×460, kết quả có thể kém tin cậy")
    return {"p": p, "loai": phan_loai(p), "ms": ms, "rong": rong, "cao": cao,
            "lech_ty_le": lech_ty_le, "canh_bao": canh_bao}


def thong_so_mo_hinh(mo_hinh):
    """Số tham số và dung lượng tệp trọng số (byte), đọc trực tiếp nên luôn khớp với tệp đang dùng."""
    return sum(t.numel() for t in mo_hinh.parameters()), os.path.getsize(TEP_MO_HINH)


def anh_mau(du_lieu, canh=176):
    """Ảnh mẫu vuông (JPEG) cho cột "Ảnh mẫu" của bảng: cắt phần giữa rồi thu nhỏ.
    Hiển thị ở 88×88 px; dùng 176 px để vẫn nét trên màn hình mật độ điểm ảnh cao."""
    with Image.open(io.BytesIO(du_lieu)) as im:
        im = ImageOps.fit(im.convert("RGB"), (canh, canh), Image.Resampling.LANCZOS)
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=85)
    return b.getvalue()
