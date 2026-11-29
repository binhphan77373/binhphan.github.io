# Phan Binh — Personal Portfolio Website

Trang web cá nhân của Phan Binh — sinh viên đại học tại Trường Đại học Bách khoa Đà Nẵng (DUT), chuyên về Deep Learning đa phương thức, Computer Vision và triển khai AI trên hệ thống nhúng.

## 🌐 Xem trang web

👉 [https://binhphan.online/](https://binhphan.online/)

---

## Giới thiệu

Đây là trang web cá nhân được host trên GitHub Pages, giới thiệu về:

- **Hồ sơ cá nhân**: Sinh viên đại học tại DUT, chuyên sâu về multimodal deep learning và computer vision
- **Kinh nghiệm làm việc**: Từ các công ty công nghệ trong và ngoài nước, phòng thí nghiệm nghiên cứu
- **Dự án nổi bật**: AI, Computer Vision, Embedded Systems
- **Tech Blog** gồm các bài viết tiếng Anh về Computer Vision và Deep Learning, từ cơ bản đến nâng cao.

---

## Công nghệ xây dựng trang web

- HTML5 + CSS3
- JavaScript (jQuery)
- GitHub Pages (hosting)

---

## Cấu trúc dự án

```
binhphan.github.io/
├── assets/
│   ├── css/            # Stylesheets
│   ├── images/         # Hình ảnh (profile, projects, publications)
│   ├── js/             # JavaScript files
│   └── pdf/            # PDF files (CV)
├── blog/index.html     # Trang blog: /blog/
├── projects/index.html # Trang dự án: /projects/
├── index.html          # Trang chủ
└── blog.html           # Chuyển hướng URL blog cũ
```

---

## URL và chạy local

Chạy các lệnh sau từ thư mục gốc của repo.

```bash
conda activate lumora
npm run dev
```

Mở `http://127.0.0.1:8000/` hoặc truy cập thẳng Tech Blog tại `http://127.0.0.1:8000/blog/`.

Menu sử dụng URL thư mục: `/`, `/projects/`, `/blog/` (không có `.html` hoặc `#projects`).
Các đường dẫn tương đối cũng hoạt động dưới tiền tố repository trên GitHub Pages.
Liên kết cũ `index.html#projects` và `blog.html` tự chuyển đến trang mới khi JavaScript được bật; `blog.html` có thêm chuyển hướng HTML dự phòng.

## Biên tập Tech Blog

Sửa bài trong `content/blog/`, dùng Markdown cho nội dung và LaTeX giữa dấu `$` hoặc `$$` cho công thức. Danh mục và mô tả bài nằm trong `content/blog/catalog.json`, còn bố cục dùng chung nằm trong `tools/blog/templates/`.

Sau khi sửa, tạo lại HTML bằng các lệnh sau trong môi trường `lumora`.

```bash
python -m pip install -r tools/blog/requirements.txt
npm run build:blog
```

Có thể xem HTML đã tạo bằng `npm run dev`. Khi push lên `main`, GitHub Actions tự tạo lại HTML từ nội dung nguồn trước khi triển khai.

## Triển khai

Thiết lập GitHub Pages một lần trong **Settings → Pages → Build and deployment → Source** bằng cách chọn **GitHub Actions**.

Workflow [Deploy GitHub Pages](.github/workflows/deploy-pages.yml) chạy khi push lên `main`. Nó cài thư viện từ `tools/blog/requirements.txt`, tạo HTML cho Tech Blog rồi triển khai trang tĩnh. Có thể chạy lại từ tab **Actions** bằng cách chọn nhánh `main`.

---

## 📧 Liên hệ

- **Email**: [binhphan77373@gmail.com](mailto:binhphan77373@gmail.com)
- **LinkedIn**: [linkedin.com/in/prog1405](https://www.linkedin.com/in/prog1405/)
- **GitHub**: [github.com/binhphan77373](https://github.com/binhphan77373)
- **Google Scholar**: [scholar.google.com/citations?user=cz7kL2oAAAAJ](https://scholar.google.com/citations?user=cz7kL2oAAAAJ&hl=vi)
- **CV**: [Xem CV](https://binhphan.online/assets/pdf/CV_Phan_Binh_2025.pdf)

---

## 📄 License

Theme được lấy cảm hứng từ [Jon Barron](https://jonbarron.info/)

© 2025 Phan Binh. All rights reserved.
