"""Readable estimates with smaller, exact asymmetric confidence bounds."""


def tex_interval(estimate, low, high, digits=1, signed=True):
    center = f"{estimate:+.{digits}f}" if signed else f"{estimate:.{digits}f}"
    return (f"${center}$ "
            rf"{{\fontsize{{6.8}}{{7.6}}\selectfont$[{low:.{digits}f},\,{high:.{digits}f}]$}}")
