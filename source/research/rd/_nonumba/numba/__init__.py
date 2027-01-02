# Pure-Python stand-in for numba.njit (numba is not installed): runs the same code uncompiled.
def njit(*a, **k):
    if len(a) == 1 and callable(a[0]) and not k:
        return a[0]
    return lambda f: f
