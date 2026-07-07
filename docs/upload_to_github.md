# 上传到 GitHub

进入这个目录后执行：

```bash
git init
git add .
git commit -m "Add MetaRAG reproduction core code"
git branch -M main
git remote add origin https://github.com/你的用户名/metarag-reproduction.git
git push -u origin main
```

不要上传：

- `.env`
- `data/`
- `outputs/`
- `ipdb.tsv`
- `ip_org.tsv`
- `ipasn*.dat`
- `MetaRAG.pdf`
- 大规模实验结果和临时文件

如果要公开仓库，建议 README 里只写论文引用，不直接放论文 PDF。
