import numpy as np
import scipy.signal
import scipy.linalg

def spod(X, nDFT, nOvlp, dt, weight=None):
    """
    Spectral Proper Orthogonal Decomposition (SPOD)
    MATLAB版 spod.m の主要機能をPythonで再現
    
    Parameters
    ----------
    X : ndarray
        入力データ。形状は (時間ステップ数, 空間グリッド数) [nt, nx]
    nDFT : int
        ブロックサイズ（ウィンドウ長）
    weight : ndarray, optional
        空間重み (nx,) または (nx, 1)。指定がない場合は一様重み。
    nOvlp : int, optional
        オーバーラップ数。指定がない場合は nDFT // 2
    dt : float, optional
        時間刻み。デフォルトは 1.0

    Returns
    -------
    L : ndarray
        固有値スペクトル (nFreq, nBlks)
    P : ndarray
        SPODモード (nFreq, nx, nModes)
    f : ndarray
        周波数ベクトル
    A : ndarray
        展開係数 (nFreq, nModes, nBlks)
    """
    
    # パラメータ設定
    nt, nx = X.shape
    if nOvlp is None:
        nOvlp = int(nDFT / 2)
    
    if weight is None:
        weight = np.ones((nx, 1))
    else:
        weight = weight.reshape(-1, 1)

    # ブロック数の計算
    nBlks = int(np.floor((nt - nOvlp) / (nDFT - nOvlp)))
    
    # 窓関数（ハミング窓）の作成と正規化
    window = scipy.signal.windows.hamming(nDFT)
    window = window / np.sqrt(np.sum(window**2)) # パワーを1に正規化（MATLAB版に準拠）
    window = window.reshape(-1, 1)

    # 周波数軸の作成
    f = np.fft.rfftfreq(nDFT, d=dt)
    nFreq = len(f)
    
    # ブロック分割とFFT計算 (Welch法)
    # MATLAB版では sqrt(dt) を掛けている点に注意
    Q_hat = np.zeros((nFreq, nx, nBlks), dtype=np.complex128)
    
    for iBlk in range(nBlks):
        offset = min(iBlk * (nDFT - nOvlp), nt - nDFT)
        timeIdx = np.arange(offset, offset + nDFT)
        
        # データの切り出し
        blk = X[timeIdx, :]
        
        # 窓関数の適用
        # broadcasting: (nDFT, nx) * (nDFT, 1)
        blk_win = blk * window
        
        # FFT (rfftは実数入力用で、片側スペクトルを返す)
        blk_hat = np.sqrt(dt) * np.fft.rfft(blk_win, axis=0)
        
        Q_hat[:, :, iBlk] = blk_hat

    # SPOD計算（周波数ごとに固有値分解）
    # 出力配列の準備
    L = np.zeros((nFreq, nBlks))
    P = np.zeros((nFreq, nx, nBlks), dtype=np.complex128)
    A = np.zeros((nFreq, nBlks, nBlks), dtype=np.complex128)
    
    # 補正係数（片側スペクトル用）
    # DC成分(0)とナイキスト周波数は2倍しないが、それ以外はエネルギーを2倍扱いにする
    correction = np.ones(nFreq)
    correction[1:-1] = 2.0 

    for iFreq in range(nFreq):
        Q_f = Q_hat[iFreq, :, :] # (nx, nBlks)
        
        # クロススペクトル密度行列 (CSD) の構築
        # M = Q' * W * Q / nBlks
        Q_weighted = Q_f * weight # broadcasting (nx, nBlks) * (nx, 1)
        M = np.dot(Q_f.conj().T, Q_weighted) / nBlks
        
        # 固有値分解 (エルミート行列用 eigh を使用)
        Lambda, Theta = scipy.linalg.eigh(M)
        
        # 降順にソート
        idx = np.argsort(Lambda)[::-1]
        Lambda = Lambda[idx]
        Theta = Theta[:, idx]
        
        # 固有ベクトル (SPODモード) の計算
        # Psi = Q * Theta * diag(1/sqrt(Lambda)/sqrt(nBlks))
        # MATLAB版の計算式を再現
        Psi = np.dot(Q_f, Theta) * (1.0 / np.sqrt(Lambda) / np.sqrt(nBlks))
        
        # 展開係数の計算
        # A = diag(sqrt(nBlks)*sqrt(Lambda)) * Theta'
        coeffs = np.dot(np.diag(np.sqrt(nBlks) * np.sqrt(Lambda)), Theta.conj().T)
        
        # 格納
        P[iFreq, :, :] = Psi
        L[iFreq, :] = np.abs(Lambda) * correction[iFreq] # 片側スペクトル補正
        A[iFreq, :, :] = coeffs

    return L, P, f, A