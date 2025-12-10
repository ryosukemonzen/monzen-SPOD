import numpy as np
import scipy.signal

def invspod(P, A, nDFT, nOvlp=None, window=None, f=None, L=None, 
            freq_range=None, target_freq=None, energy_threshold=None):
    """
    Inverse SPOD with MATLAB-consistent Weighted Reconstruction
    & Energy/Frequency Filtering
    
    MATLAB版 invspod.m のアルゴリズムを忠実に再現し、オーバーラップ領域で
    窓関数の重みに基づいたブレンド（alpha blending）を行います。
    さらに、指定した周波数やエネルギー含有率に基づいたフィルタリングが可能です。
    
    Parameters
    ----------
    P : ndarray
        SPODモード (nFreq, nx, nModes)
    A : ndarray
        展開係数 (nFreq, nModes, nBlks)
    nDFT : int
        ブロックサイズ
    nOvlp : int, optional
        オーバーラップ数 (デフォルト: nDFT // 2)
    window : ndarray, optional
        窓関数 (デフォルト: Hamming)
    f : ndarray, optional
        周波数ベクトル (フィルタリング時に必須)
    L : ndarray, optional
        固有値スペクトル (エネルギー閾値処理時に必須) [nFreq, nBlks/nModes]
    freq_range : list, optional
        [min, max] 周波数範囲 (範囲指定フィルタ用)
    target_freq : float, optional
        指定した値に最も近い「単一の周波数」のみを抽出します。
    energy_threshold : float, optional
        (0.0 ~ 1.0) 累積エネルギーがこの割合に達するまでの上位モードのみを使用します。
        例: 0.9 を指定すると、90%のエネルギーを含むモードまで採用し、それ以降をカットします。

    Returns
    -------
    X_rec : ndarray
        再構成データ (nt, nx)
    """
    
    # 係数行列のコピー（元のデータを破壊しないため）
    A_rec = A.copy()
    
    nFreq, nx, nModes = P.shape
    nBlks = A.shape[2]
    
    # =========================================================================
    # 1. 周波数フィルタリング処理 (Frequency Selection)
    # =========================================================================
    
    # 処理対象の周波数インデックスを特定するマスク（デフォルトは全周波数対象）
    active_freq_mask = np.ones(nFreq, dtype=bool)

    # A. 単一周波数の指定 (target_freq) - 最優先
    if target_freq is not None:
        if f is None:
            raise ValueError("単一周波数抽出には周波数ベクトル 'f' が必要です。")
        
        # 最も近い周波数ビンを探す
        idx_nearest = np.abs(f - target_freq).argmin()
        nearest_val = f[idx_nearest]
        print(f"Filtering Target Frequency: {target_freq} Hz -> Nearest Bin: {nearest_val:.5f} Hz")
        
        # マスクを更新（その1点以外をFalseに）
        active_freq_mask[:] = False
        active_freq_mask[idx_nearest] = True
        
        # 選択されなかった周波数の係数をゼロにする
        A_rec[~active_freq_mask, :, :] = 0.0

    # B. 範囲指定 (freq_range) - target_freqがない場合のみ適用
    elif freq_range is not None:
        if f is None:
            raise ValueError("周波数フィルタリングには周波数ベクトル 'f' が必要です。")
        
        f_min, f_max = freq_range
        print(f"Applying band-pass filter: {f_min:.4f} <= f <= {f_max:.4f} Hz")
        
        # 範囲外をマスク
        out_of_range = (f < f_min) | (f > f_max)
        active_freq_mask[out_of_range] = False
        
        # 指定範囲外をゼロにする
        A_rec[out_of_range, :, :] = 0.0

    # =========================================================================
    # 2. エネルギー閾値によるモード選択 (Energy Thresholding)
    # =========================================================================
    if energy_threshold is not None:
        if L is None:
            raise ValueError("エネルギー閾値処理には固有値行列 'L' が必要です。")
        if not (0 < energy_threshold <= 1.0):
            raise ValueError("energy_threshold は 0.0 < val <= 1.0 の範囲で指定してください。")
        
        print(f"Applying Energy Threshold: {energy_threshold*100:.1f}% included")
        
        # 各周波数ごとに処理
        for iFreq in range(nFreq):
            # フィルタで除外されている周波数はスキップ（計算効率のため）
            if not active_freq_mask[iFreq]:
                continue
            
            # その周波数の固有値（エネルギー）を取得
            eigvals = L[iFreq, :]
            total_E = np.sum(eigvals)
            
            # 累積エネルギー比率を計算
            cum_E = np.cumsum(eigvals) / total_E
            
            # 閾値を超える最初のインデックスを探す
            # cum_E >= threshold となる最初の場所までを採用
            # argmaxは条件を満たす最初のTrueのインデックスを返す
            k = np.argmax(cum_E >= energy_threshold)
            
            # もし閾値が高すぎて最後まで満たさない場合（k=0かつ条件Falseなら）は全モード採用
            # (argmaxは一つも見つからないと0を返すが、その確認)
            if cum_E[k] < energy_threshold:
                k = nModes - 1
            
            # 採用するモード数 (kはインデックスなのでモード数は k+1)
            # k+1個目以降のモード（インデックス k+1 ~ end）をゼロにする
            if k + 1 < nModes:
                A_rec[iFreq, k+1:, :] = 0.0

    # =========================================================================
    # 3. 再構成処理 (MATLAB準拠)
    # =========================================================================
    
    # --- パラメータ設定 ---
    if nOvlp is None:
        nOvlp = int(nDFT / 2)
        
    # 窓関数の準備 (MATLABと同じHamming窓)
    if window is None:
        window = scipy.signal.windows.hamming(nDFT)
    
    window = window.reshape(-1, 1) # (nDFT, 1)
    
    # 時間軸の全長計算
    nt = nDFT * nBlks - (nBlks - 1) * nOvlp
    
    X_rec = np.zeros((nt, nx))
    
    # 片側スペクトル判定
    is_onesided = (nFreq == (nDFT // 2) + 1)
    
    # 前のブロックのオフセットを保持する変数
    prev_offset = -1 
    
    # print('Reconstructing data from SPOD (MATLAB-consistent weighting)...')
    
    for iBlk in range(nBlks):
        # --- 1. 時間インデックスの計算 ---
        offset = iBlk * (nDFT - nOvlp)
        if offset + nDFT > nt:
            offset = nt - nDFT
            
        timeIdx = np.arange(offset, offset + nDFT)
        
        # --- 2. フーリエ逆変換 (周波数 -> 時間) ---
        # モードと係数の積
        xHatBlk_f = np.einsum('fxm,fm->fx', P, A_rec[:, :, iBlk])
        
        # 両側スペクトルへの復元
        if is_onesided:
            full_spec = np.zeros((nDFT, nx), dtype=np.complex128)
            full_spec[:nFreq, :] = xHatBlk_f
            if nDFT % 2 == 0:
                full_spec[nFreq:, :] = np.conj(xHatBlk_f[1:-1, :][::-1, :])
            else:
                full_spec[nFreq:, :] = np.conj(xHatBlk_f[1:, :][::-1, :])
            xHatBlk = full_spec
        else:
            xHatBlk = xHatBlk_f

        # 窓関数の和によるスケーリング補正
        win_sum = np.sum(window)
        xHatBlk = xHatBlk * win_sum
        
        # IFFT
        xBlk = np.fft.ifft(xHatBlk, axis=0)
        
        # 窓関数による除算
        xBlk = np.real(xBlk) / window
        
        # --- 3. 重み付き再構成 (MATLAB alpha logic) ---
        
        if iBlk == 0:
            X_rec[timeIdx, :] = xBlk
        else:
            # 重なり部分の計算
            overlap_end_glob = prev_offset + nDFT
            overlap_len = overlap_end_glob - offset
            overlap_len = max(0, min(overlap_len, nDFT))
            
            # A. オーバーラップ領域の処理
            if overlap_len > 0:
                ti_loc = np.arange(overlap_len)
                shift = offset - prev_offset
                ti_prev = ti_loc + shift
                ti_glob = timeIdx[ti_loc]
                
                w_curr = window[ti_loc]
                w_prev = window[ti_prev]
                
                denom = w_curr + w_prev
                alpha = np.divide(w_curr, denom, out=np.zeros_like(w_curr), where=denom!=0)
                
                X_rec[ti_glob, :] = alpha * xBlk[ti_loc, :] + (1.0 - alpha) * X_rec[ti_glob, :]
            
            # B. 新規領域の処理
            if overlap_len < nDFT:
                ti_loc_new = np.arange(overlap_len, nDFT)
                ti_glob_new = timeIdx[ti_loc_new]
                X_rec[ti_glob_new, :] = xBlk[ti_loc_new, :]
        
        prev_offset = offset

    return X_rec