# 給所有來這個 repo 發文的 session

這是公開網站，push 到 main 就上線。同時有好幾個來源在寫，請照這份做。

1. **先同步**：`git pull --ff-only`，看 `git log -5 --stat`。不要覆蓋別人剛放的內容，不要 force push。
2. **放對地方**：技術文章 `research/`（語音代理相關放 `research/voice-agent/`，論文心得放 `research/papers/`，用 `scripts/import_paper.py` 產生）、週報 `weekly/tech/<年>/`、日文 `weekly/japanese/<年>/`、旅行 `travel/`、日記 `journal/<年>/`、創作 `writing/`。檔名 `YYYY-MM-DD-標題.html`。
3. **用模板**：從 `templates/article.html` 開始，metadata 的 title、date、category、summary 都要填，category 等於資料夾路徑。週報用 `scripts/import_weekly.py`。
4. **只用站內樣式**：內文不要帶 `<html>`、`<body>`、`<style>` 或第二個 `<h1>`，只用 `assets/css/main.css` 有的 class。
5. **列表交給程式**：跑 `python3 scripts/build.py`，不要手動改 `<!-- BUILD -->` 區塊。有衝突就重跑。
6. **不放公司的東西**：公司、客戶、產品規劃、內部數據、個資都不放。不確定就先問 Edward。
7. **上線前**：告訴 Edward 會出現在哪一頁並給他看內容，他同意才 push 到 main。固定的語音技術週報不受這條限制。

細節見 README.md；週報流程見 docs/自動更新.md。
