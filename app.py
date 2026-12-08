"""app.py – Giao diện web hỗ trợ phân loại ảnh mô bệnh học ung thư vú.

Đồ án: Nghiên cứu xây dựng mô hình nhẹ trong phân loại ung thư vú.
Mô hình: Student KD (MobileNetV2 chắt lọc tri thức từ Teacher ResNet-50).

Bố cục kiểu trạm làm việc giải phẫu bệnh số: thanh bên (thông tin mô hình, hướng dẫn), băng tiêu đề,
vùng tải ảnh, 6 thẻ chỉ số và bảng kết quả 8 cột (lọc, xuất CSV, xóa từng dòng hoặc xóa tất cả).
Định dạng nằm trong giao_dien.css. Phiên bản trước (xem chi tiết từng ảnh) lưu ở ban_cu_chi_tiet_tung_anh/.

Chạy thử (PowerShell, trong thư mục dự án):  py -3.14 -m streamlit run app.py
"""
import base64
import html
import traceback
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

from mo_hinh_app import NGUONG, VUNG_KHONG_CHAC, anh_mau, du_doan, nap_mo_hinh, thong_so_mo_hinh

THU_MUC = Path(__file__).parent
DINH_DANG = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
NHAN_NGAN = {"ac": "Ác tính", "lanh": "Lành tính", "khong_chac": "Không chắc chắn", "loi": "Ảnh lỗi"}
NHAN_CSV = {"ac": "Ác tính (Malignant)", "lanh": "Lành tính (Benign)",
            "khong_chac": "Không chắc chắn", "loi": "Ảnh lỗi"}
BO_LOC = ["tat_ca", "ac", "lanh", "khong_chac", "loi"]
LUU_Y = "Kết quả chỉ mang tính hỗ trợ; kết luận chẩn đoán cuối cùng do bác sĩ quyết định."

# Biểu tượng nét (đường dẫn SVG theo bộ Lucide, giấy phép ISC), dùng làm mặt nạ CSS
BIEU_TUONG = {
    "kinh": '<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/><path d="M9 14h2"/>'
            '<path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/><path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>',
    "khoa": '<rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "tai_len": '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/><path d="M12 12v9"/>'
               '<path d="m16 16-4-4-4 4"/>',
    "anh": '<path d="M18 22H4a2 2 0 0 1-2-2V6"/><path d="m22 13-1.296-1.296a2.41 2.41 0 0 0-3.408 0L11 18"/>'
           '<circle cx="12" cy="8" r="2"/><rect width="16" height="16" x="6" y="2" rx="2"/>',
    "anh_loi": '<line x1="2" x2="22" y1="2" y2="22"/><path d="M10.41 10.41a2 2 0 1 1-2.83-2.83"/>'
               '<line x1="13.5" x2="6" y1="13.5" y2="21"/><line x1="18" x2="21" y1="12" y2="15"/>'
               '<path d="M3.59 3.59A1.99 1.99 0 0 0 3 5v14a2 2 0 0 0 2 2h14c.55 0 1.052-.22 1.41-.59"/>'
               '<path d="M21 15V5a2 2 0 0 0-2-2H9"/>',
    "canh_bao": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
                '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "thong_tin": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
}

st.set_page_config(page_title="Hỗ trợ phân loại ảnh mô bệnh học ung thư vú",
                   page_icon="🔬", layout="wide", initial_sidebar_state="auto")


# ---------------------------------------------------------------- Hàm phụ
def so(x, n=1):
    """Định dạng số kiểu Việt Nam: dấu phẩy thập phân."""
    return f"{x:.{n}f}".replace(".", ",")


def dung_luong(byte):
    return f"{so(byte / 1024 ** 2, 2)} MB" if byte >= 1024 ** 2 else f"{so(byte / 1024)} KB"


def bieu_tuong(ten):
    return f'<i class="ic ic-{ten}" aria-hidden="true"></i>'


def css_bieu_tuong():
    """Biến CSS --i-<tên> chứa SVG dạng data URI (st.html loại bỏ thẻ <svg> nên phải vẽ bằng mặt nạ)."""
    def uri(ruot, net="black"):
        svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{net}' "
               f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{ruot.replace(chr(34), chr(39))}</svg>")
        return f'url("data:image/svg+xml,{quote(svg)}")'
    bien = [f"--i-{ten}:{uri(ruot)};" for ten, ruot in BIEU_TUONG.items()]
    bien.append(f"--i-tai_len_mau:{uri(BIEU_TUONG['tai_len'], '#0284C7')};")   # biểu tượng có màu, dùng làm nền
    return ":root{" + "".join(bien) + "}"


def chen_giao_dien():
    css = (THU_MUC / "giao_dien.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}{css_bieu_tuong()}</style>")


def khoi_tao_phien():
    ss = st.session_state
    if "khoa_tai" not in ss:
        ss.khoa_tai = 0      # đổi khóa của ô tải ảnh = làm trống ô (dùng cho "Xóa tất cả")
        ss.kq = {}           # file_id -> kết quả, để mỗi ảnh chỉ phân loại một lần
        ss.da_bo = set()     # file_id các ảnh người dùng đã xóa khỏi bảng


def bo_anh(file_id):
    st.session_state.da_bo.add(file_id)


def xoa_tat_ca():
    ss = st.session_state
    ss.khoa_tai += 1
    ss.kq, ss.da_bo = {}, set()


# ---------------------------------------------------------------- Thanh bên và băng tiêu đề
def thanh_ben(t_nap, so_tham_so, byte_tep):
    thong_tin = [
        ("Tên mô hình", "Student KD", ""),
        ("Kiến trúc", "MobileNetV2 chắt lọc tri thức từ ResNet-50", "doc"),
        ("Tập dữ liệu", "BreakHis (40X – 400X)", ""),
        ("Số tham số", f"{so(so_tham_so / 1e6, 2)} triệu", "so"),
        ("Dung lượng", f"{so(byte_tep / 1e6, 2)} MB", "so"),
        ("Thiết bị", "CPU", ""),
        ("Thời gian nạp mô hình", f"{so(t_nap, 2)} giây", "so"),
    ]
    dong = "".join(
        f'<div class="tt-dong{" doc" if kieu == "doc" else ""}"><span class="nhan">{nhan}</span>'
        f'<span class="gt{" so" if kieu == "so" else ""}">{gt}</span></div>' for nhan, gt, kieu in thong_tin)
    nguong = f"{so(VUNG_KHONG_CHAC[0], 2)} – {so(VUNG_KHONG_CHAC[1], 2)}"
    dong += (f'<div class="tt-dong doc"><span class="nhan">Ngưỡng không chắc chắn</span>'
             f'<span class="huy-hieu-nguong" title="Cố định trước khi đánh giá, không chỉnh trên giao diện">'
             f'{bieu_tuong("khoa")}{nguong}</span></div>')
    buoc = ["Chọn một hoặc nhiều ảnh mô học.", "Chờ hệ thống xử lý và phân loại ảnh.",
            "Xem kết quả hoặc tải bảng kết quả CSV."]
    ds_buoc = "".join(f'<div class="buoc"><span class="so-buoc">{i}</span><div><b>Bước {i}:</b> {b}</div></div>'
                      for i, b in enumerate(buoc, 1))
    st.sidebar.html(f'<div class="sb-tieu">THÔNG TIN MÔ HÌNH</div>{dong}<hr class="sb-ke">'
                    f'<div class="sb-tieu">HƯỚNG DẪN SỬ DỤNG</div>{ds_buoc}')


def bang_tieu_de(san_sang):
    trang_thai = ('<div class="bd-trang-thai"><i></i>Hệ thống sẵn sàng · CPU</div>' if san_sang else
                  '<div class="bd-trang-thai loi"><i></i>Chưa nạp được mô hình</div>')
    st.html(f"""
<div class="bang-dau">
  <div class="bd-trai">
    <span class="bd-icon">{bieu_tuong("kinh")}</span>
    <div><div class="bd-ten">HỆ THỐNG HỖ TRỢ PHÂN LOẠI ẢNH MÔ BỆNH HỌC</div>
         <div class="bd-phu">PHÂN LOẠI MÔ BỆNH HỌC VÚ</div></div>
  </div>
  {trang_thai}
</div>""")


# ---------------------------------------------------------------- Tải ảnh và phân loại
def phan_loai_anh_moi(files, mo_hinh):
    """Chỉ phân loại các ảnh chưa có kết quả; bỏ kết quả của ảnh đã gỡ khỏi ô tải ảnh.
    Trả về danh sách (file_id, kết quả) theo thứ tự tải lên, không gồm các ảnh đã xóa khỏi bảng."""
    ss = st.session_state
    con = {f.file_id for f in files}
    ss.kq = {k: v for k, v in ss.kq.items() if k in con}
    ss.da_bo &= con
    moi = [f for f in files if f.file_id not in ss.kq]
    if moi:
        thanh = st.progress(0.0, text=f"Đang phân loại 0/{len(moi)} ảnh…")
        for i, f in enumerate(moi, 1):
            du_lieu = f.getvalue()
            kq = {"ten": f.name, "byte": f.size}
            try:
                kq.update(du_doan(du_lieu, mo_hinh))
                kq["anh"] = "data:image/jpeg;base64," + base64.b64encode(anh_mau(du_lieu)).decode()
            except Exception:              # tệp hỏng hoặc không phải ảnh: ghi nhận lỗi, xử lý tiếp
                kq.update({"loai": "loi", "p": None, "ms": None, "rong": None, "cao": None,
                           "lech_ty_le": False, "canh_bao": ["Tệp hỏng hoặc không phải ảnh"], "anh": None})
            ss.kq[f.file_id] = kq
            thanh.progress(i / len(moi), text=f"Đang phân loại {i}/{len(moi)} ảnh…")
        thanh.empty()
    return [(f.file_id, ss.kq[f.file_id]) for f in files if f.file_id not in ss.da_bo]


def an_chip_da_bo(files):
    """Ẩn chip của các ảnh đã xóa khỏi bảng. Streamlit không cho gỡ riêng một tệp khỏi ô tải ảnh từ
    Python, nên ẩn chip theo vị trí: thứ tự chip trùng thứ tự danh sách tệp trả về."""
    vi_tri = [i for i, f in enumerate(files, 1) if f.file_id in st.session_state.da_bo]
    if vi_tri:
        chon = ",".join(f'[data-testid="stFileChips"]>div:first-child>div:nth-child({i})' for i in vi_tri)
        st.html(f"<style>{chon}{{display:none!important}}</style>")


def khu_tai_anh(mo_hinh):
    with st.container(key="the_tai_anh", gap="small"):
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            st.html('<div><div class="tieu-the">Phân loại ảnh mô bệnh học vú</div>'
                    '<div class="mo-ta-the">Ảnh được phân loại ngay sau khi tải lên; '
                    'có thể thêm ảnh hoặc xóa từng ảnh bất cứ lúc nào.</div></div>', width="content")
            cho_dem = st.empty()
        files = st.file_uploader("Chọn ảnh mô bệnh học", type=DINH_DANG, accept_multiple_files=True,
                                 label_visibility="collapsed", key=f"tai_anh_{st.session_state.khoa_tai}")
        files = files or []
        ket_qua = phan_loai_anh_moi(files, mo_hinh)
        an_chip_da_bo(files)
        if ket_qua:
            tong_byte = sum(kq["byte"] for _, kq in ket_qua)
            cho_dem.html(f'<span class="dem-tai mono">{len(ket_qua)} ảnh – {dung_luong(tong_byte)}</span>',
                         width="content")
    return ket_qua


# ---------------------------------------------------------------- Thẻ chỉ số
def the_chi_so(ket_qua):
    n = len(ket_qua)
    dem = {k: sum(kq["loai"] == k for _, kq in ket_qua) for k in NHAN_NGAN}
    tong_ms = sum(kq["ms"] or 0 for _, kq in ket_qua)
    so_anh_do = n - dem["loi"]
    ty_le = (lambda k: f'<span class="so">{so(100 * dem[k] / n)}%</span>') if n else (lambda k: "–")
    the = [
        ("tong", "Tổng số ảnh", str(n), "đã phân loại" if n else "chưa có ảnh"),
        ("ac", "Ác tính", str(dem["ac"]), ty_le("ac")),
        ("lanh", "Lành tính", str(dem["lanh"]), ty_le("lanh")),
        ("kcc", "Không chắc chắn", str(dem["khong_chac"]), ty_le("khong_chac")),
        ("loi", "Ảnh lỗi", str(dem["loi"]), ty_le("loi")),
        ("tg", "Tổng thời gian (giây)", so(tong_ms / 1000, 2),
         f'TB <span class="so">{so(tong_ms / so_anh_do / 1000, 3)} s</span>/ảnh' if so_anh_do else "–"),
    ]
    st.html('<div class="kpi-vo"><div class="kpi-luoi">' + "".join(
        f'<div class="kpi {lop}"><span class="kpi-nhan">{nhan}</span><span class="kpi-so">{gt}</span>'
        f'<span class="kpi-phu">{phu}</span></div>' for lop, nhan, gt, phu in the) + "</div></div>")


# ---------------------------------------------------------------- Bảng kết quả
def o_dong(stt, kq):
    """HTML lưới 7 cột của một dòng (cột "Thao tác" là nút Streamlit đặt bên cạnh)."""
    ten = html.escape(kq["ten"])
    loai, p = kq["loai"], kq["p"]
    if kq["anh"]:
        anh = f'<img class="anh-mau" src="{kq["anh"]}" alt="Ảnh mẫu {ten}">'
    else:
        anh = f'<span class="anh-mau" title="Không đọc được ảnh">{bieu_tuong("anh_loi")}</span>'
    meta = f'<span>{dung_luong(kq["byte"])}</span>'
    if kq["rong"]:
        meta += f'<span>{kq["rong"]} × {kq["cao"]} px</span>'
    lech = (f'<span class="lech">{bieu_tuong("canh_bao")}Tỷ lệ khung khác ảnh chuẩn 700×460</span>'
            if kq["lech_ty_le"] else "")
    nghieng = ""
    if loai == "khong_chac":
        nghieng = f'<small>Nghiêng về {"ác tính" if p >= NGUONG else "lành tính"}</small>'
    if p is None:
        xs = '<span class="khong-co">Không đọc được tệp</span>'
        tin_cay, thoi_gian = '<span class="o-so mo" data-nhan="Độ tin cậy">–</span>', \
                             '<span class="o-so mo" data-nhan="Thời gian (giây)">–</span>'
    else:
        xs = (f'<b>{so(p, 4)}</b><div class="thang-do"><div class="ray">'
              f'<i style="width:{p * 100:.2f}%"></i></div></div>')
        tin_cay = f'<span class="o-so" data-nhan="Độ tin cậy">{so(100 * max(p, 1 - p))}%</span>'
        thoi_gian = f'<span class="o-so" data-nhan="Thời gian (giây)">{so(kq["ms"] / 1000, 3)}</span>'
    return (f'<div class="luoi kq-{loai}">'
            f'<span class="o-stt">{stt}</span>{anh}'
            f'<div class="o-ten"><b>{ten}</b><div class="meta">{meta}</div>{lech}</div>'
            f'<div class="o-kq"><span class="nhan-kq">{NHAN_NGAN[loai]}</span>{nghieng}</div>'
            f'<div class="o-xs">{xs}</div>{tin_cay}{thoi_gian}</div>')


def tieu_de_cot():
    thang = (f'<div class="thang-chu"><span>0</span><span class="vung" style="left:40%">{so(VUNG_KHONG_CHAC[0], 2)}</span>'
             f'<span class="vung" style="left:60%">{so(VUNG_KHONG_CHAC[1], 2)}</span>'
             f'<span style="left:100%">1</span></div>')
    return ('<div class="luoi">'
            '<span class="o-dau">STT</span><span class="o-dau">Ảnh mẫu</span><span class="o-dau">Tên tệp ảnh</span>'
            '<span class="o-dau">Kết quả dự đoán</span>'
            f'<div class="o-dau">Xác suất ác tính<em>P(Malignant)</em>{thang}</div>'
            '<span class="o-dau phai">Độ tin cậy</span><span class="o-dau phai">Thời gian (giây)</span></div>')


def tep_csv(ds):
    dong = []
    for stt, kq in ds:
        p = kq["p"]
        dong.append({
            "STT": stt, "Tên tệp ảnh": kq["ten"], "Dung lượng (KB)": round(kq["byte"] / 1024, 1),
            "Kích thước ảnh (px)": f"{kq['rong']}x{kq['cao']}" if kq["rong"] else "",
            "Kết quả dự đoán": NHAN_CSV[kq["loai"]],
            "Xác suất ác tính P(Malignant)": None if p is None else round(p, 4),
            "Độ tin cậy (%)": None if p is None else round(100 * max(p, 1 - p), 1),
            "Thời gian (giây)": None if kq["ms"] is None else round(kq["ms"] / 1000, 3),
            "Ghi chú": "; ".join(kq["canh_bao"]),
        })
    return pd.DataFrame(dong).to_csv(index=False).encode("utf-8-sig")


def bang_ket_qua(ket_qua):
    ss = st.session_state
    danh_so = [(stt, fid, kq) for stt, (fid, kq) in enumerate(ket_qua, 1)]   # STT giữ nguyên khi lọc
    dem = {k: sum(kq["loai"] == k for _, kq in ket_qua) for k in NHAN_NGAN}
    dem["tat_ca"] = len(ket_qua)
    loc = ss.get("loc") or "tat_ca"
    ds = [(stt, fid, kq) for stt, fid, kq in danh_so if loc == "tat_ca" or kq["loai"] == loc]

    with st.container(key="the_bang", gap=None):
        with st.container(key="thanh_bang", horizontal=True, vertical_alignment="center"):
            st.html(f'<div class="tieu-bang">DANH SÁCH ẢNH VÀ KẾT QUẢ DỰ ĐOÁN'
                    f'<small>{len(ds)}/{len(ket_qua)} ảnh</small></div>')
        with st.container(key="hang_loc", horizontal=True, vertical_alignment="center",
                          horizontal_alignment="distribute", gap="small"):
            st.segmented_control(
                "Lọc theo kết quả", BO_LOC, default="tat_ca", required=True, key="loc",
                format_func=lambda k: f"{'Tất cả' if k == 'tat_ca' else NHAN_NGAN[k]} ({dem[k]})",
                label_visibility="collapsed", disabled=not ket_qua)
            with st.container(horizontal=True, gap="small", width="content"):
                st.download_button(
                    "Xuất CSV", tep_csv([(stt, kq) for stt, _, kq in ds]) if ds else b"",
                    file_name="ket_qua_phan_loai.csv" if loc == "tat_ca" else f"ket_qua_phan_loai_{loc}.csv",
                    mime="text/csv", type="primary", icon=":material/download:", on_click="ignore",
                    disabled=not ds, key="xuat_csv", help="Xuất các dòng đang hiển thị (UTF-8 có BOM, mở được bằng Excel).")
                st.button("Xóa tất cả", icon=":material/delete_sweep:", on_click=xoa_tat_ca,
                          disabled=not ket_qua, key="xoa_tat_ca")

        if not ket_qua:
            st.html(f'<div class="trong">{bieu_tuong("anh")}<b>Chưa có ảnh nào</b>'
                    'Tải ảnh lên ở khung phía trên, kết quả của từng ảnh sẽ hiện tại đây.</div>')
            return

        with st.container(key="dau_bang", horizontal=True, vertical_alignment="center", gap="small", wrap=False):
            st.html(tieu_de_cot())
            st.html('<div class="o-dau o-thao-tac">Thao tác</div>', width=88)
        if not ds:
            st.html(f'<div class="trong">{bieu_tuong("anh")}<b>Không có ảnh nào thuộc nhóm '
                    f'“{NHAN_NGAN[loc]}”</b>Chọn “Tất cả” để xem lại toàn bộ danh sách.</div>')
        for stt, fid, kq in ds:
            with st.container(key=f"dong_{fid}", horizontal=True, vertical_alignment="center", gap="small",
                              wrap=False):
                st.html(o_dong(stt, kq))
                st.button("Xóa", icon=":material/delete:", key=f"bo_{fid}", type="tertiary",
                          on_click=bo_anh, args=(fid,), width=88)


# ---------------------------------------------------------------- Trang chính
def main():
    chen_giao_dien()
    khoi_tao_phien()
    try:
        with st.spinner("Đang nạp mô hình Student KD…"):
            mo_hinh, t_nap = nap_mo_hinh()
        san_sang = True
    except Exception:
        traceback.print_exc()
        mo_hinh, t_nap, san_sang = None, 0.0, False

    bang_tieu_de(san_sang)
    if not san_sang:
        st.error("Không nạp được mô hình Student KD. Hãy kiểm tra tệp mo_hinh\\student_kd_trien_khai.pt.")
        return
    thanh_ben(t_nap, *thong_so_mo_hinh(mo_hinh))

    ket_qua = khu_tai_anh(mo_hinh)
    the_chi_so(ket_qua)
    bang_ket_qua(ket_qua)
    st.html(f'<div class="luu-y">{bieu_tuong("thong_tin")}<span>{LUU_Y}</span></div>')


try:
    main()
except Exception:
    traceback.print_exc()        # ghi chi tiết ra cửa sổ chạy server; người dùng chỉ thấy thông báo chung
    st.error("Đã xảy ra lỗi không mong muốn. Vui lòng tải lại trang và thử lại.")
