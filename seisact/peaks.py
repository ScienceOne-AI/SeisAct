import numpy as np

def _detect_peaks(
    x: np.ndarray,
    mph: int = None,
    mpd: int = 1,
    threshold: float = 0,
    edge: str = "rising",
    kpsh: bool = False,
    valley: bool = False,
    topk: int = None,
) -> np.ndarray:
    """Detect peaks in data based on their amplitude and other features.

    Args:
        x (np.ndarray): data.
        mph (int, optional): detect peaks that are greater than minimum peak height
            (if parameter `valley` is False) or peaks that are smaller than maximum
            peak height (if parameter `valley` is True). Defaults to None.
        mpd (int, optional): detect peaks that are at least separated by minimum peak
            distance (in number of data). Defaults to 1.
        threshold (float, optional): detect peaks (valleys) that are greater (smaller)
            than `threshold` in relation to their immediate neighbors. Defaults to 0.
        edge (str, optional): {None, 'rising', 'falling', 'both'} for a flat peak, keep
            only the rising edge ('rising'), only the falling edge ('falling'), both
            edges ('both'), or don't detect a flat peak (None). Defaults to "rising".
        kpsh (bool, optional): keep peaks with same height even if they are closer
            than `mpd`. Defaults to False.
        valley (bool, optional): if True (1), detect valleys (local minima)
            instead of peaks. Defaults to False.
        topk (int, optional): only the top-k height peaks can be retained. Defaults to None.

    Returns:
        np.ndarray: indeces of the peaks in `x`. like [[11][35] ... [89]]

    Modified from:
        https://github.com/demotu/BMC/blob/master/functions/_detect_peaks.py
    """
    x = np.atleast_1d(x).astype("float32")
    if x.size < 3:
        return np.array([], dtype=int)
    if valley:
        x = -x
        if mph is not None:
            mph = -mph
    # find indices of all peaks
    dx = x[1:] - x[:-1]
    # handle NaN's
    indnan = np.where(np.isnan(x))[0]
    if indnan.size:
        x[indnan] = np.inf
        dx[np.where(np.isnan(dx))[0]] = np.inf
    ine, ire, ife = np.array([[], [], []], dtype=int)
    if not edge:
        ine = np.where((np.hstack((dx, 0)) < 0) & (np.hstack((0, dx)) > 0))[0]
    else:
        if edge.lower() in ["rising", "both"]:
            ire = np.where((np.hstack((dx, 0)) <= 0) & (np.hstack((0, dx)) > 0))[0]
        if edge.lower() in ["falling", "both"]:
            ife = np.where((np.hstack((dx, 0)) < 0) & (np.hstack((0, dx)) >= 0))[0]
    ind = np.unique(np.hstack((ine, ire, ife)))
    # handle NaN's
    if ind.size and indnan.size:
        # NaN's and values close to NaN's cannot be peaks
        ind = ind[
            np.in1d(
                ind, np.unique(np.hstack((indnan, indnan - 1, indnan + 1))), invert=True
            )
        ]
    # first and last values of x cannot be peaks
    if ind.size and ind[0] == 0:
        ind = ind[1:]
    if ind.size and ind[-1] == x.size - 1:
        ind = ind[:-1]
    # remove peaks < minimum peak height
    if ind.size and mph is not None:
        ind = ind[x[ind] >= mph]
    # remove peaks - neighbors < threshold
    if ind.size and threshold > 0:
        dx = np.min(np.vstack([x[ind] - x[ind - 1], x[ind] - x[ind + 1]]), axis=0)
        ind = np.delete(ind, np.where(dx < threshold)[0])
    # detect small peaks closer than minimum peak distance
    if ind.size and mpd > 1:
        ind = ind[np.argsort(x[ind])][::-1]  # sort ind by peak height
        # Top-k inds
        if topk is not None:
            ind = ind[:topk]
        idel = np.zeros(ind.size, dtype=bool)
        for i in range(ind.size):
            if not idel[i]:
                # keep peaks with the same height if kpsh is True
                idel = idel | (ind >= ind[i] - mpd) & (ind <= ind[i] + mpd) & (
                    x[ind[i]] > x[ind] if kpsh else True
                )
                idel[i] = 0  # Keep current peak
        # remove the small peaks and sort back the indices by their occurrence
        ind = np.sort(ind[~idel])

    return ind

