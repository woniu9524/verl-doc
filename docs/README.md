# verl 文档

## 构建文档

```bash
# 如果你想查看自动生成的 API docstring，请确保 verl 在 python 路径中。例如，通过以下方式安装 verl：
# pip install .. -e[test]

# 安装构建文档所需的依赖。
pip install -r requirements-docs.txt

# 构建文档。
make clean
make html
```

## 在浏览器中打开文档

```bash
python -m http.server -d _build/html/
```
在浏览器中打开 http://localhost:8000 来查看文档。你也可以将 `_build/html/index.html` 文件直接拖到本地浏览器中查看。