#!/usr/bin/env python3
"""
股票智能预测后端引擎 v7.2
纯 numpy/pandas 实现，无 sklearn/xgboost 依赖

功能：
- 数据获取：东方财富 K 线 API（支持任意 A 股代码）
- 特征工程：MA/RSI/MACD/KDJ/布林带/ATR/波动率/对数收益率/差分/动量
- 预测模型：10 模型集成（见下）
- 回测：滚动窗口验证
- 输出：JSON 供前端加载

运行方式：
  python stock_predictor_backend.py
"""

import json, os, math, time, re
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
from urllib.parse import quote

# ===================== 配置 =====================
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(WORK_DIR, 'cache')
OUTPUT_DIR = WORK_DIR
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEFAULT_CODE = "688525"
DEFAULT_DAYS = 20  # 预测窗口

# 支持任意代码，不依赖行业数据库
STOCK_INDUSTRY = {
    "688525": "semiconductor", "688012": "semiconductor", "688322": "semiconductor",
    "688981": "semiconductor", "688041": "semiconductor", "688008": "semiconductor",
    "603986": "semiconductor", "600584": "semiconductor", "301308": "semiconductor",
    "000021": "semiconductor", "688256": "ai", "603019": "ai",
    "002230": "ai", "601138": "ai", "300124": "ai",
    "688111": "software", "300033": "software", "300059": "software",
    "002594": "hardware", "300274": "new_energy", "002050": "hardware",
    "600580": "hardware", "688390": "new_energy", "002015": "new_energy",
    "301301": "biotech", "300346": "biotech", "688017": "biotech",
}

INDUSTRY_INFO = {
    "semiconductor": {"name": "半导体", "etf": "512480"},
    "ai": {"name": "人工智能", "etf": "159819"},
    "software": {"name": "软件服务", "etf": "515230"},
    "hardware": {"name": "电子硬件", "etf": "159997"},
    "new_energy": {"name": "新能源", "etf": "516160"},
    "biotech": {"name": "生物医药", "etf": "512290"},
}


# ===================== 数据获取 =====================

def get_secid(code):
    """根据股票代码判断市场前缀（支持 SH/SZ/BJ/HK 后缀）"""
    code = re.sub(r'\.SH$|\.SZ$|\.BJ$|\.HK$|\.US$', '', code).strip()
    # 沪市（6xx、688、689）
    if code.startswith('6') or code.startswith('688') or code.startswith('689'):
        return f"1.{code}", code
    # 深市（0xx、3xx、002xx、300xx）
    if code.startswith('0') or code.startswith('3') or code.startswith('002') or code.startswith('300') or code.startswith('301'):
        return f"0.{code}", code
    # 北京证券交易所（8xx、4xx）
    if code.startswith('8') or code.startswith('4') or code.startswith('43'):
        return f"0.{code}", code
    # 港股
    if code.startswith('9') or code.startswith('0'):
        return f"0.{code}", code
    return f"1.{code}", code


def get_cache_path(code):
    """获取缓存文件路径"""
    return os.path.join(CACHE_DIR, f'kline_{code}.json')


def fetch_klines(code, limit=500, use_cache=True):
    """从东方财富获取 K 线数据，支持缓存"""
    secid, clean_code = get_secid(code)
    cache_path = get_cache_path(clean_code)
    
    # 1. 尝试读取缓存
    if use_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if data.get('data') and data['data'].get('klines'):
                name = data['data'].get('name', clean_code)
                klines = data['data']['klines']
                return name, klines, True
        except Exception:
            pass
    
    # 2. 从网络获取
    url = (
        f"https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
        f"&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
        f"&klt=101&fqt=0&end=20500101&lmt={limit}"
    )
    try:
        resp = requests.get(url, timeout=15, headers={'User-Agent': 'Mozilla/5.0'})
        resp.raise_for_status()
        data = resp.json()
        if not data.get('data') or not data['data'].get('klines'):
            return None, None, False
        name = data['data'].get('name', clean_code)
        klines = data['data']['klines']
        # 保存缓存
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        return name, klines, False
    except Exception as e:
        print(f"  [网络获取失败] {e}")
        return None, None, False


def parse_klines(klines):
    """解析 K 线字符串列表为 DataFrame"""
    rows = []
    for line in klines:
        p = line.split(',')
        rows.append({
            'date': p[0],
            'open': float(p[1]),
            'close': float(p[2]),
            'high': float(p[3]),
            'low': float(p[4]),
            'volume': float(p[5]),
            'amount': float(p[6]),
            'amplitude': float(p[7]),
            'pctChange': float(p[8]),
            'change': float(p[9]),
            'turnover': float(p[10]) if len(p) > 10 else 0,
        })
    return pd.DataFrame(rows)


# ===================== 特征工程 =====================

def calculate_features(df):
    """计算所有技术指标，纯 numpy/pandas"""
    d = df.copy()
    close = d['close'].values
    high = d['high'].values
    low = d['low'].values
    n = len(close)
    
    # MA
    for window in [5, 10, 20, 60, 120, 250]:
        d[f'MA{window}'] = pd.Series(close).rolling(window=window).mean().values
    
    # RSI(14)
    delta = pd.Series(close).diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    d['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    ema12 = pd.Series(close).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(close).ewm(span=26, adjust=False).mean()
    d['DIF'] = ema12 - ema26
    d['DEA'] = d['DIF'].ewm(span=9, adjust=False).mean()
    d['MACD'] = 2 * (d['DIF'] - d['DEA'])
    
    # Bollinger
    bb_mid = d['MA20']
    bb_std = pd.Series(close).rolling(20).std()
    d['BB_MID'] = bb_mid
    d['BB_UP'] = bb_mid + 2 * bb_std
    d['BB_LOW'] = bb_mid - 2 * bb_std
    
    # KDJ
    low_min = pd.Series(low).rolling(9).min()
    high_max = pd.Series(high).rolling(9).max()
    rsv = 100 * (pd.Series(close) - low_min) / (high_max - low_min)
    rsv = rsv.fillna(50)
    k = rsv.copy()
    d_val = rsv.copy()
    for i in range(1, n):
        k.iloc[i] = (2/3) * k.iloc[i-1] + (1/3) * rsv.iloc[i]
        d_val.iloc[i] = (2/3) * d_val.iloc[i-1] + (1/3) * k.iloc[i]
    d['K'] = k
    d['D'] = d_val
    d['J'] = 3 * k - 2 * d_val
    
    # ATR
    tr1 = d['high'] - d['low']
    tr2 = abs(d['high'] - d['close'].shift(1))
    tr3 = abs(d['low'] - d['close'].shift(1))
    d['TR'] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    d['ATR'] = d['TR'].rolling(14).mean()
    
    # 20日年化波动率
    log_ret = np.log(d['close'] / d['close'].shift(1))
    d['vol20'] = log_ret.rolling(20).std() * np.sqrt(252)
    
    # 对数收益率
    d['log_ret'] = log_ret
    
    # 一阶差分
    d['diff1'] = d['close'].diff()
    d['diff_pct'] = d['close'].pct_change()
    
    # 动量
    d['mom5'] = d['close'] / d['close'].shift(5) - 1
    d['mom20'] = d['close'] / d['close'].shift(20) - 1
    
    # 成交量比
    d['vol_ratio'] = d['volume'] / d['volume'].rolling(20).mean()
    
    return d


# ===================== 预测模型 =====================

class BaseModel:
    def fit(self, data): raise NotImplementedError
    def predict(self, days=5): raise NotImplementedError


class LinearRegressionModel(BaseModel):
    """加权最小二乘线性回归"""
    def fit(self, data, lookback=60):
        self.close = data['close'].values
        self.n = len(self.close)
        lb = min(lookback, self.n)
        recent = self.close[-lb:]
        x = np.arange(lb)
        weights = np.power(0.95, np.arange(lb-1, -1, -1))
        w_sum = weights.sum()
        wx_mean = (weights * x).sum() / w_sum
        wy_mean = (weights * recent).sum() / w_sum
        cov = (weights * (x - wx_mean) * (recent - wy_mean)).sum()
        var = (weights * (x - wx_mean) ** 2).sum()
        self.slope = cov / (var + 1e-9)
        self.intercept = wy_mean - self.slope * wx_mean
        fitted = self.slope * x + self.intercept
        mse = (weights * (recent - fitted) ** 2).sum() / w_sum
        self.std_err = np.sqrt(mse)
        return self
    
    def predict(self, days=20):
        lb = min(60, self.n)
        preds = self.slope * np.arange(lb, lb + days) + self.intercept
        preds = np.clip(preds, self.close[-1] * 0.7, self.close[-1] * 1.3)
        ci = self.std_err * 1.5
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.8).tolist()
        }


class ExponentialSmoothingModel(BaseModel):
    """Holt 双参数指数平滑"""
    def fit(self, data):
        self.close = data['close'].values
        alpha, beta = 0.3, 0.1
        level = self.close[0]
        trend = self.close[1] - self.close[0] if len(self.close) > 1 else 0
        for i in range(1, len(self.close)):
            prev_level = level
            level = alpha * self.close[i] + (1 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1 - beta) * trend
        self.level = level
        self.trend = trend
        return self
    
    def predict(self, days=20):
        preds = self.level + np.arange(1, days + 1) * self.trend
        ci = abs(self.trend) * 3 + self.close[-1] * 0.03
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.85).tolist()
        }


class ARIMA_110_Model(BaseModel):
    """ARIMA(1,1,0): 一阶差分自回归
    y_t = y_{t-1} + phi * (y_{t-1} - y_{t-2}) + epsilon
    """
    def fit(self, data, lookback=40):
        close = data['close'].values
        self.latest = close[-1]
        # 一阶差分
        diff = np.diff(close)
        lb = min(lookback, len(diff))
        recent_diff = diff[-lb:]
        # 自回归系数 phi（差分的自相关系数）
        if len(recent_diff) < 2:
            self.phi = 0
        else:
            x = recent_diff[:-1]
            y = recent_diff[1:]
            cov = np.mean(x * y) - np.mean(x) * np.mean(y)
            var = np.var(x) + 1e-9
            self.phi = np.clip(cov / var, -0.8, 0.8)
        self.diff_mean = np.mean(recent_diff)
        self.diff_std = np.std(recent_diff) + 1e-9
        return self
    
    def predict(self, days=20):
        preds = []
        current = self.latest
        for i in range(days):
            next_diff = self.phi * (current - self.latest) + self.diff_mean
            # 均值回归约束：差分趋向于0
            next_diff *= (1 - 0.05 * i)  # 随时间衰减
            current += next_diff
            current = np.clip(current, self.latest * 0.7, self.latest * 1.3)
            preds.append(current)
        preds = np.array(preds)
        ci = self.diff_std * np.sqrt(np.arange(1, days + 1)) * 2
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.8).tolist()
        }


class KalmanFilterModel(BaseModel):
    """简易卡尔曼滤波：状态空间估计"""
    def fit(self, data):
        close = data['close'].values
        n = len(close)
        # 状态：价格，观测：价格
        x = close[0]  # 初始状态
        P = 1.0  # 初始协方差
        Q = 0.01  # 过程噪声
        R = np.var(close[:20]) if n >= 20 else 1.0  # 观测噪声
        
        states = []
        for z in close:
            # 预测
            x_pred = x
            P_pred = P + Q
            # 更新
            K = P_pred / (P_pred + R + 1e-9)
            x = x_pred + K * (z - x_pred)
            P = (1 - K) * P_pred
            states.append(x)
        
        self.states = np.array(states)
        self.x = x
        self.P = P
        self.Q = Q
        self.R = R
        self.latest = close[-1]
        # 趋势估计：用最近滤波状态的一阶差分
        self.trend = np.mean(np.diff(self.states[-10:])) if len(self.states) >= 10 else 0
        return self
    
    def predict(self, days=20):
        preds = []
        x = self.x
        for i in range(days):
            x = x + self.trend  # 状态预测
            # 观测噪声随时间增长
            P = self.P + self.Q * (i + 1)
            ci = np.sqrt(P + self.R) * 2
            preds.append(x)
        preds = np.array(preds)
        # 均值回归约束
        preds = np.clip(preds, self.latest * 0.7, self.latest * 1.3)
        ci = np.sqrt(self.P + self.R) * 2 * np.sqrt(np.arange(1, days + 1))
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.8).tolist()
        }


class GARCH_EWMA_Model(BaseModel):
    """指数加权条件方差：GARCH-like"""
    def fit(self, data, decay=0.94):
        close = data['close'].values
        log_ret = np.log(close[1:] / close[:-1])
        # EWMA 方差
        var = log_ret[0] ** 2
        for i in range(1, len(log_ret)):
            var = decay * var + (1 - decay) * log_ret[i] ** 2
        self.vol = np.sqrt(var)  # 条件标准差
        self.latest = close[-1]
        # 用 EWMA 均值做趋势预测
        self.mean_ret = 0
        for i in range(1, len(log_ret)):
            self.mean_ret = decay * self.mean_ret + (1 - decay) * log_ret[i]
        return self
    
    def predict(self, days=20):
        preds = self.latest * np.exp(np.arange(1, days + 1) * self.mean_ret)
        # GARCH 效应：波动率随 sqrt(t) 增长
        ci = self.latest * self.vol * np.sqrt(np.arange(1, days + 1)) * 2.5
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.8).tolist()
        }


class MeanReversionModel(BaseModel):
    """均值回归：向 MA20 回归"""
    def fit(self, data):
        self.close = data['close'].values
        self.ma20 = data['MA20'].iloc[-1] if 'MA20' in data.columns else self.close[-1]
        self.latest = self.close[-1]
        self.gap = self.ma20 - self.latest
        return self
    
    def predict(self, days=20):
        preds = self.latest + self.gap * (1 - np.power(0.9, np.arange(1, days + 1)))
        ci = abs(self.gap) * 0.5 + self.latest * 0.02
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.85).tolist()
        }


class MomentumModel(BaseModel):
    """动量反转：RSI + 动量"""
    def fit(self, data):
        self.close = data['close'].values
        self.rsi = data['RSI'].iloc[-1] if 'RSI' in data.columns else 50
        n = len(self.close)
        r5 = (self.close[-1] / self.close[-5] - 1) if n >= 5 else 0
        self.drift = r5 / 5
        if self.rsi < 30:
            self.drift += 0.005
        elif self.rsi > 70:
            self.drift -= 0.005
        if r5 > 0.2:
            self.drift *= -0.3
        return self
    
    def predict(self, days=20):
        preds = self.close[-1] * np.cumprod(1 + self.drift + np.zeros(days))
        ci = abs(self.drift) * self.close[-1] * 5
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.85).tolist()
        }


class TreeStumpModel(BaseModel):
    """单特征回归树桩：非线性
    用 MA20 偏离率作为分裂特征，拟合价格变化
    """
    def fit(self, data):
        close = data['close'].values
        ma20 = data['MA20'].values
        # 特征：偏离率
        feat = (close - ma20) / (ma20 + 1e-9)
        # 目标：下一日价格变化
        target = np.diff(close)
        valid = ~np.isnan(feat) & ~np.isnan(np.concatenate([[0], target]))
        feat = feat[valid]
        target = target[valid[:-1]] if len(valid) > len(target) else target[:len(feat)-1]
        feat = feat[:len(target)]
        
        if len(feat) < 10:
            self.split = 0
            self.left_mean = 0
            self.right_mean = 0
        else:
            # 遍历所有可能的分裂点，找到最小 MSE
            best_mse = float('inf')
            self.split = 0
            self.left_mean = 0
            self.right_mean = 0
            for i in range(1, len(feat)):
                split = feat[i]
                left = target[feat < split]
                right = target[feat >= split]
                if len(left) < 2 or len(right) < 2:
                    continue
                mse = np.var(left) * len(left) + np.var(right) * len(right)
                if mse < best_mse:
                    best_mse = mse
                    self.split = split
                    self.left_mean = np.mean(left)
                    self.right_mean = np.mean(right)
        
        self.latest = close[-1]
        self.feat_latest = (close[-1] - ma20[-1]) / (ma20[-1] + 1e-9) if not np.isnan(ma20[-1]) else 0
        return self
    
    def predict(self, days=20):
        preds = []
        current = self.latest
        for i in range(days):
            feat = (current - self.latest) / (self.latest + 1e-9) + self.feat_latest
            if feat < self.split:
                current += self.left_mean
            else:
                current += self.right_mean
            current = np.clip(current, self.latest * 0.7, self.latest * 1.3)
            preds.append(current)
        preds = np.array(preds)
        ci = abs(self.left_mean if self.feat_latest < self.split else self.right_mean) * 3 + self.latest * 0.02
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.8).tolist()
        }


class BaggingEnsembleModel(BaseModel):
    """树桩 Bagging：8 个不同特征树桩"""
    def fit(self, data):
        close = data['close'].values
        self.latest = close[-1]
        # 8 个特征：MA偏离、RSI、KDJ、动量、波动率、MACD、成交量比、ATR
        features = {
            'ma_dev': (close - data['MA20'].values) / (data['MA20'].values + 1e-9),
            'rsi': data['RSI'].values,
            'kdj': (data['K'].values - 50) / 50,
            'mom': data['close'].pct_change(5).values,
            'vol': np.nan_to_num(data['vol20'].values, nan=0.2),
            'macd': data['MACD'].values / (data['close'].values + 1e-9),
            'vol_ratio': np.nan_to_num(data['vol_ratio'].values, nan=1.0),
            'atr': data['ATR'].values / (data['close'].values + 1e-9),
        }
        
        self.stumps = []
        target = np.diff(close)
        
        for name, feat in features.items():
            valid = ~np.isnan(feat) & ~np.isnan(np.concatenate([[0], target]))
            if len(valid) < len(feat):
                valid = valid[:len(feat)]
            f = feat[valid]
            t = target[:len(f)]
            f, t = f[:len(t)], t[:len(f)]
            
            if len(f) < 10:
                continue
            
            # 随机采样（Bagging）
            idx = np.random.choice(len(f), size=min(len(f), 50), replace=False)
            f_sample = f[idx]
            t_sample = t[idx]
            
            best_mse = float('inf')
            split, left_mean, right_mean = 0, 0, 0
            for i in range(1, len(f_sample)):
                s = f_sample[i]
                left = t_sample[f_sample < s]
                right = t_sample[f_sample >= s]
                if len(left) < 2 or len(right) < 2:
                    continue
                mse = np.var(left) * len(left) + np.var(right) * len(right)
                if mse < best_mse:
                    best_mse = mse
                    split = s
                    left_mean = np.mean(left)
                    right_mean = np.mean(right)
            
            self.stumps.append({
                'name': name, 'split': split,
                'left_mean': left_mean, 'right_mean': right_mean
            })
        
        return self
    
    def predict(self, days=20):
        preds = np.zeros(days)
        for stump in self.stumps:
            feat = 0  # 简化：使用当前偏离
            drift = stump['left_mean'] if feat < stump['split'] else stump['right_mean']
            p = self.latest + np.cumsum(np.full(days, drift))
            preds += np.array(p)
        if len(self.stumps) > 0:
            preds = preds / len(self.stumps)
        preds = np.clip(preds, self.latest * 0.7, self.latest * 1.3)
        ci = abs(preds[-1] - self.latest) * 0.5 + self.latest * 0.02
        return {
            'preds': preds.tolist(),
            'upper': (preds + ci).tolist(),
            'lower': np.maximum(preds - ci, preds * 0.8).tolist()
        }


# ===================== 集成模型 =====================

def adaptive_ensemble(data, models, days=20):
    """自适应贝叶斯集成：基于最近回测误差动态加权"""
    close = data['close'].values
    all_keys = list(models.keys())
    all_results = {k: models[k].fit(data).predict(days) for k in all_keys}
    
    # 计算最近回测误差（20-40 日滚动窗口）
    errors = []
    for key in all_keys:
        total_err = 0
        count = 0
        for i in range(20, min(len(close) - 5, 40), 5):
            train_data = data.iloc[:i]
            try:
                pred = models[key].fit(train_data).predict(5)
                err = abs(pred['preds'][4] - close[i + 4])
                if not np.isnan(err):
                    total_err += err
                    count += 1
            except:
                pass
        errors.append(total_err / count if count > 0 else 999)
    
    # 贝叶斯加权：1/误差^2
    inv_errs = [1 / (e + 1e-9) ** 2 for e in errors]
    sum_inv = sum(inv_errs)
    weights = [e / sum_inv for e in inv_errs] if sum_inv > 0 else [1/len(all_keys)] * len(all_keys)
    
    preds = []
    upper = []
    lower = []
    for i in range(days):
        s = sum(weights[j] * all_results[all_keys[j]]['preds'][i] for j in range(len(all_keys)))
        u = sum(weights[j] * all_results[all_keys[j]]['upper'][i] for j in range(len(all_keys)))
        l = sum(weights[j] * all_results[all_keys[j]]['lower'][i] for j in range(len(all_keys)))
        preds.append(s)
        upper.append(u)
        lower.append(l)
    
    return {
        'preds': preds,
        'upper': upper,
        'lower': lower,
        'weights': [{ 'key': all_keys[i], 'name': all_keys[i], 'weight': round(weights[i] * 100, 1) } for i in range(len(all_keys))]
    }


# ===================== 回测 =====================

def backtest_model(model, data, win=60, step=5):
    """滚动窗口回测"""
    close = data['close'].values
    actuals = []
    preds = []
    for i in range(win, len(close) - step, step):
        train = data.iloc[:i]
        try:
            p = model.fit(train).predict(step)
            preds.append(p['preds'][step - 1])
            actuals.append(close[i + step - 1])
        except:
            pass
    
    if len(preds) == 0:
        return None
    
    preds = np.array(preds)
    actuals = np.array(actuals)
    
    mse = np.mean((preds - actuals) ** 2)
    mae = np.mean(np.abs(preds - actuals))
    mape = np.mean(np.abs((preds - actuals) / actuals)) * 100
    
    # 方向准确率
    dir_correct = 0
    for i in range(1, len(preds)):
        if (preds[i] - preds[i-1]) * (actuals[i] - actuals[i-1]) > 0:
            dir_correct += 1
    dir_acc = dir_correct / max(1, len(preds) - 1) * 100
    
    # 最大回撤和夏普
    rets = (preds - actuals) / actuals
    peak = 0
    max_dd = 0
    for r in rets:
        peak = max(peak, r)
        max_dd = min(max_dd, r - peak)
    
    mean_ret = np.mean(rets)
    std_ret = np.std(rets) + 1e-9
    sharpe = mean_ret / std_ret
    
    return {
        'samples': len(preds),
        'rmse': round(np.sqrt(mse), 2),
        'mae': round(mae, 2),
        'mape': round(mape, 2),
        'dirAcc': round(dir_acc, 1),
        'maxDD': round(max_dd, 4),
        'sharpe': round(sharpe, 2)
    }


# ===================== 主流程 =====================

def run_prediction(code):
    print(f"开始分析: {code}")
    
    # 1. 获取数据（支持网络+缓存）
    name, klines, is_cached = fetch_klines(code, limit=500)
    if not name:
        print("  获取数据失败，无网络且无缓存")
        return None
    if is_cached:
        print("  [已使用本地缓存]")
    else:
        print(f"  [网络获取成功] {name}")
    
    df = parse_klines(klines)
    if len(df) < 60:
        print(f"  数据不足: {len(df)} 天")
        return None
    
    # 2. 特征工程
    df = calculate_features(df)
    
    # 3. 初始化模型
    all_models = {
        'LinearRegression': LinearRegressionModel(),
        'ExponentialSmoothing': ExponentialSmoothingModel(),
        'ARIMA_110': ARIMA_110_Model(),
        'KalmanFilter': KalmanFilterModel(),
        'GARCH_EWMA': GARCH_EWMA_Model(),
        'MeanReversion': MeanReversionModel(),
        'Momentum': MomentumModel(),
        'TreeStump': TreeStumpModel(),
        'BaggingEnsemble': BaggingEnsembleModel(),
    }
    
    # 4. 运行所有模型
    predictions = {}
    for key, model in all_models.items():
        try:
            model.fit(df)
            predictions[key] = model.predict(20)
        except Exception as e:
            print(f"  {key} 预测失败: {e}")
    
    # 5. 自适应集成
    try:
        ensemble = adaptive_ensemble(df, all_models, 20)
        predictions['AdaptiveEnsemble'] = ensemble
    except Exception as e:
        print(f"  集成失败: {e}")
    
    # 6. 回测
    backtests = {}
    for key, model in all_models.items():
        try:
            bt = backtest_model(model, df, 60, 5)
            if bt:
                backtests[key] = bt
        except Exception as e:
            print(f"  {key} 回测失败: {e}")
    
    # 7. 行业信息（未知代码返回"未知"，不报错）
    industry_key = STOCK_INDUSTRY.get(code, None)
    industry = INDUSTRY_INFO.get(industry_key, {'name': '未知', 'etf': ''})
    
    # 8. 提取最新数据
    latest = df.iloc[-1]
    latest_data = {
        'date': str(latest['date']),
        'close': round(latest['close'], 2),
        'open': round(latest['open'], 2),
        'high': round(latest['high'], 2),
        'low': round(latest['low'], 2),
        'volume': round(latest['volume'], 0),
        'amount': round(latest['amount'], 2),
        'amplitude': round(latest['amplitude'], 2),
        'pctChange': round(latest['pctChange'], 2),
        'turnover': round(latest['turnover'], 2),
        'RSI': round(latest['RSI'], 1) if not pd.isna(latest['RSI']) else None,
        'DIF': round(latest['DIF'], 2) if not pd.isna(latest['DIF']) else None,
        'DEA': round(latest['DEA'], 2) if not pd.isna(latest['DEA']) else None,
        'MACD': round(latest['MACD'], 2) if not pd.isna(latest['MACD']) else None,
        'K': round(latest['K'], 1) if not pd.isna(latest['K']) else None,
        'D': round(latest['D'], 1) if not pd.isna(latest['D']) else None,
        'J': round(latest['J'], 1) if not pd.isna(latest['J']) else None,
        'MA5': round(latest['MA5'], 2) if not pd.isna(latest['MA5']) else None,
        'MA20': round(latest['MA20'], 2) if not pd.isna(latest['MA20']) else None,
        'MA60': round(latest['MA60'], 2) if not pd.isna(latest['MA60']) else None,
        'MA120': round(latest['MA120'], 2) if not pd.isna(latest['MA120']) else None,
        'BB_UP': round(latest['BB_UP'], 2) if not pd.isna(latest['BB_UP']) else None,
        'BB_MID': round(latest['BB_MID'], 2) if not pd.isna(latest['BB_MID']) else None,
        'BB_LOW': round(latest['BB_LOW'], 2) if not pd.isna(latest['BB_LOW']) else None,
        'ATR': round(latest['ATR'], 2) if not pd.isna(latest['ATR']) else None,
        'vol20': round(latest['vol20'], 4) if not pd.isna(latest['vol20']) else None,
    }
    
    # 9. 组装输出
    output = {
        'code': code,
        'name': name,
        'industry': industry,
        'latest': latest_data,
        'klines': klines,
        'predictions': predictions,
        'backtests': backtests,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # 10. 保存（默认名 + 代码命名）
    output_path = os.path.join(OUTPUT_DIR, 'predictions.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    # 同时保存代码命名的文件，方便前端查询
    code_path = os.path.join(OUTPUT_DIR, f'predictions_{code}.json')
    with open(code_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"  完成，输出: {output_path} 和 {code_path}")
    print(f"  回测最佳模型: {min(backtests.items(), key=lambda x: x[1]['rmse'])[0] if backtests else '无'}")
    return output


if __name__ == '__main__':
    # 默认分析 688525
    import sys
    code = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CODE
    result = run_prediction(code)
    if result:
        print(f"\n输出文件: predictions_{code}.json")
    else:
        print("\n预测失败")
    run_prediction(code)
