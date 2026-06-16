#!/usr/bin/env python3
"""
股票预测云端服务 - Flask 版本（含登录保护）
"""

import os, sys, json, traceback
from datetime import datetime
from functools import wraps

from flask import Flask, jsonify, send_from_directory, request, session, redirect
from flask_cors import CORS

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORK_DIR)

sys.path.insert(0, WORK_DIR)
import stock_predictor_backend as backend

# ===================== 配置 =====================
app = Flask(__name__, static_folder='.', static_url_path='')
app.secret_key = os.environ.get('SECRET_KEY', 'alphapred-secret-key-2024')
CORS(app)

# 登录凭证（生产环境建议通过环境变量设置）
VALID_USERS = {
    os.environ.get('LOGIN_USER', 'admin'): os.environ.get('LOGIN_PASS', 'alphapred2024')
}

# ===================== 登录保护 =====================
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get('logged_in'):
            # API 请求返回 401，页面请求重定向
            if request.path.startswith('/api/'):
                return jsonify({'error': 'unauthorized'}), 401
            return redirect('/login')
        return f(*args, **kwargs)
    return decorated

# ===================== 路由 =====================
@app.route('/login')
def login_page():
    if session.get('logged_in'):
        return redirect('/app')
    return send_from_directory('.', 'login.html')

@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json() or {}
    username = data.get('username', '').strip()
    password = data.get('password', '')
    
    if VALID_USERS.get(username) == password:
        session['logged_in'] = True
        session['username'] = username
        return jsonify({'success': True})
    return jsonify({'success': False, 'error': '用户名或密码错误'}), 401

@app.route('/api/logout', methods=['POST'])
def api_logout():
    session.clear()
    return jsonify({'success': True})

@app.route('/app')
@login_required
def app_page():
    return send_from_directory('.', 'stock_predictor_v7.html')

@app.route('/')
def index():
    if session.get('logged_in'):
        return redirect('/app')
    return redirect('/login')

@app.route('/api/predict/<code>')
@login_required
def api_predict(code):
    if not code or code.lower() == 'predict':
        return jsonify({'error': 'missing code'}), 400
    try:
        result = backend.run_prediction(code)
        if result is None:
            return jsonify({'error': f'failed to fetch data for {code}'}), 500
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health():
    return jsonify({'status': 'ok', 'time': datetime.now().isoformat()})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, threaded=True)
