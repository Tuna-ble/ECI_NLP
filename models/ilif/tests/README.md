# Kiểm thử iLIF trên CPU

Dùng môi trường kiểm thử riêng Python 3.10+, không nâng gói của môi trường train Python 3.7 đã ghim. Cần NumPy <2, torch CPU, google-api-python-client và google-auth-httplib2. Google client chỉ dùng với HTTP server local trong test, không cần đăng nhập Google.

Ví dụ với uv:

```bash
uv venv --python 3.10 /tmp/ilif-tests
uv pip install --python /tmp/ilif-tests/bin/python 'numpy<2' \
  'torch==2.6.0+cpu' google-api-python-client google-auth-httplib2 \
  --extra-index-url https://download.pytorch.org/whl/cpu
/tmp/ilif-tests/bin/python -m unittest discover -s models/ilif/tests -v
```

Để kiểm phiên bản cũ, thay torch bằng `torch==1.13.1+cpu`. Test serialization ghi rõ `weights_only=False` vì checkpoint do chính test tạo chứa cả RNG NumPy; không thay mặc định đọc checkpoint trong source train của run đã hoàn tất.

Đọc văn bản bằng UTF-8, không phụ thuộc encoding hệ điều hành. Evidence có `runs/evidence/** -text` trong `.gitattributes` để Git không đổi newline dù `core.autocrlf=true`; kiểm `SHA256SUMS` sau checkout. Đây là rule giữ nguyên byte evidence, không phải thay đổi dữ liệu thực nghiệm.
