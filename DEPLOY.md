# 股票预测系统 - 云端部署指南

## 方案一：Render（推荐，免费）

Render 提供免费 Web 服务，支持 Docker 部署，无需信用卡。

### 步骤：

1. **注册账号**
   - 访问 https://render.com
   - 使用 GitHub 账号登录（或注册新账号）

2. **创建 GitHub 仓库**（如果没有）
   - 访问 https://github.com/new
   - 仓库名：`stock-predictor`
   - 上传以下文件到仓库：
     ```
     app.py
     stock_predictor_backend.py
     stock_predictor_v7.html
     requirements.txt
     Dockerfile
     render.yaml
     Procfile
     ```

3. **在 Render 部署**
   - 登录 Render → Dashboard → New → Web Service
   - 选择 GitHub 仓库 `stock-predictor`
   - 配置：
     - Name: `stock-predictor`
     - Runtime: Docker
     - Plan: Free
   - 点击 Create Web Service
   - 等待部署完成（约 2-3 分钟）

4. **访问**
   - 部署完成后，获得 URL：`https://stock-predictor-xxx.onrender.com`
   - 打开即可使用，支持实时查询任意 A 股

---

## 方案二：Railway（备选）

1. 访问 https://railway.app
2. 使用 GitHub 登录
3. New Project → Deploy from GitHub repo
4. 选择仓库，Railway 自动识别 `railway.toml` 和 `Dockerfile`
5. 部署完成后获得 URL

---

## 方案三：自有云服务器（阿里云/腾讯云/AWS）

### 使用 Docker 部署：

```bash
# 1. 安装 Docker（如未安装）
# 2. 克隆代码到服务器
# 3. 构建并运行
docker build -t stock-predictor .
docker run -d -p 8080:8080 --name stock-predictor stock-predictor
```

访问 `http://服务器IP:8080`

---

## 方案四：本地 Docker（测试用）

```bash
cd stock_tracker
docker build -t stock-predictor .
docker run -p 8080:8080 stock-predictor
```

访问 http://localhost:8080

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `app.py` | Flask 云端后端入口 |
| `stock_predictor_backend.py` | 核心预测引擎（无需修改） |
| `stock_predictor_v7.html` | 前端页面（无需修改） |
| `requirements.txt` | Python 依赖 |
| `Dockerfile` | Docker 构建配置 |
| `render.yaml` | Render 平台配置 |
| `Procfile` | Heroku 平台配置 |
| `railway.toml` | Railway 平台配置 |

## 云端优势

- 服务器可访问东方财富 API，实时查询任意 A 股
- 无需本地安装 Python 环境
- 手机/平板/电脑均可访问
- 无需启动本地服务器

## 注意

- Render 免费实例在无请求时会休眠，首次访问可能需要 30 秒启动
- 免费实例每月有 750 小时运行限制
