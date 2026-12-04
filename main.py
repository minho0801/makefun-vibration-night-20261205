"""Robust time-domain classification of positive vibration amplitudes."""
from bisect import bisect_left
import json
from math import log
import os
from pathlib import Path
from statistics import median


def active_set(times, values):
    """Find a low floor; a modest separation needs support across time."""
    z = [log(x) for x in values]
    ordered = sorted(z)
    n = len(z)
    best = (0.0, None)
    strong = best
    for i in range(2, n):
        gap = ordered[i] - ordered[i - 1]
        if gap < 0.39 or n - i < 3:
            continue
        lo = ordered[i // 2]
        hi = ordered[(i + n) // 2]
        if hi - lo < 1.25:
            continue
        scale = ordered[(i - 1)*3//4] - ordered[(i - 1)//4]
        score = gap + 0.25*min(hi - lo, 4) - 0.42*scale
        choice = (score, (i, (ordered[i] + ordered[i-1])*0.5, hi - lo, gap))
        if score > best[0]:
            best = choice
        if gap >= 0.83 and score > strong[0]:
            strong = choice
    for _, split in (best, strong):
        if split is None:
            break
        count, cut, contrast, gap = split
        high = [i for i, y in enumerate(z) if y > cut]
        if count >= 6 and high[0] == count and contrast < 2.65:
            continue
        if gap < 0.83:
            low = [i for i, y in enumerate(z) if y <= cut]
            span = min(7, 0.16*(times[-1]-times[0]))
            if len(low)<3 or times[low[-1]]-times[low[0]]<span:
                continue
            if times[high[-1]]-times[high[0]]<span:
                continue
            if sum((a<=cut)!=(b<=cut) for a,b in zip(z,z[1:]))<3:
                continue
        return high, z
    return list(range(n)), z


def without_glitches(y):
    noise = median(abs(b-a) for a,b in zip(y,y[1:]))
    limit = max(0.33, min(0.85, 4.5*noise))
    keep = [True]*len(y)
    for i in range(1,len(y)-1):
        a,b,c = y[i-1:i+2]
        if abs(a-c) < 0.75*limit and (b > max(a,c)+limit or b < min(a,c)-limit):
            keep[i] = False
    for i,d in ((0,1),(len(y)-1,-1)):
        neighbors = [y[i+d*k] for k in (1,2)]
        if max(neighbors)-min(neighbors) < 0.75*limit and abs(y[i]-median(neighbors)) > 1.25*limit:
            keep[i] = False
    return keep


def trim_restart(t, y, source, keep):
    """Mask a short overshoot when readings after a restart actually settle."""
    cadence = median(b-a for a,b in zip(t,t[1:]))
    for i in range(1,len(t)):
        if source[i]-source[i-1] == 1 and t[i]-t[i-1] < max(4,4*cadence):
            continue
        start = bisect_left(t,t[i]+2.5,i+1)
        stop = min(bisect_left(t,t[i]+10,start),start+16)
        bottom = [y[j] for j in range(start,stop) if keep[j]]
        if len(bottom)<3:
            continue
        settled = median(bottom)
        if y[i] < settled+0.20:
            continue
        for j in range(i,min(start,i+8)):
            if y[j] < settled+0.14:
                break
            keep[j] = False


def bins(t,y):
    width = max(0.65,(t[-1]-t[0])/320)
    x,z = [],[]
    i = 0
    while i < len(t):
        j = bisect_left(t,t[i]+width,i+1)
        x.append((t[i]+t[j-1])*0.5)
        z.append(median(y[i:j]))
        i = j
    return x,z


def bracket(t, activity, sample):
    idx = bisect_left(activity,sample)
    a = activity[max(0,idx-1)]
    return (t[a]+t[sample])*0.5


def late_short(t, src, clean_t, clean, indices, base, spread):
    """C is a separate last-resort test on the original active clock."""
    threshold = base + max(0.073,3.0*spread)
    j = len(clean)
    while j and clean[j-1] > threshold:
        j -= 1
    if not (2 <= len(clean)-j <= 5 and j >= 6):
        return False
    index = indices[j]
    if index < 6 or t[-1] - (t[index-1]+t[index])*0.5 >= 7:
        return False
    tail = median(clean[j:])
    if tail - median(clean[max(0,j-7):j]) < max(0.067,2.4*spread):
        return False
    earlier = [clean_t[k] for k in range(j) if clean[k] >= tail-max(0.065,1.8*spread)]
    if len(earlier)>=2 and earlier[-1]-earlier[0]>=1.5:
        return False
    restart = src[index]-src[index-1]>1 or t[index]-t[index-1]>=3.5
    if restart and clean[-1] < clean[j]-max(0.055,spread):
        return False
    return True


def persistent_step(x,y,k):
    """Only reject small shifts that resemble the overall operating range."""
    ordered = sorted(y)
    m = len(y)-1
    width = ordered[9*m//10]-ordered[m//10]
    duration = x[-1]-x[0]
    head = min(k,bisect_left(x,x[0]+0.28*duration))
    tail = bisect_left(x,x[-1]-max(4,0.24*duration))
    old = median(y[:max(2,head)])
    later = y[tail:]
    lift = median(later)-old
    if lift>=0.135:
        return True
    if lift < max(0.063,0.67*width):
        return False
    return sum(v>=old+0.54*lift for v in later)*3 >= len(later)*2


def acceleration_anchor(x,y,k,base,spread,end):
    """Optional local anchor, only for a shelf followed by a much steeper rise."""
    span = x[-1]-x[0]
    if spread<0.030 or end-base<0.58:
        return None
    width = max(4, min(9,0.10*span))
    quiet = bisect_left(x,x[k]+width,k+1)
    if quiet-k<3 or median(y[k:quiet])-base>0.28*(end-base):
        return None
    for i in range(k+1,bisect_left(x,x[k]+min(28,0.34*span),k+1)):
        a = bisect_left(x,x[i]-width,0,i)
        b = bisect_left(x,x[i]+0.62*width,i+1)
        c = bisect_left(x,x[i]+1.48*width,b)
        if i-a<3 or b-i<2 or c-b<2:
            continue
        old = y[a:i]
        mid = len(old)//2
        local = median(old)
        lift = median(y[i:b])-local
        growth = median(y[b:c])-median(y[i:b])
        ceiling = sorted(old)[3*(len(old)-1)//4]
        if (abs(median(old[mid:])-median(old[:mid])) <= 0.10
                and lift>=0.072 and y[i]>=ceiling+0.025
                and growth>=max(0.125,1.08*lift)):
            return x[i],ceiling+0.025
    return None


def infer(times, amplitudes):
    active, logs = active_set(times, amplitudes)
    unknown = ('insufficient_data', None)
    flat = ('no_change', None)
    if len(active)<15:
        return unknown
    t = [times[i] for i in active]
    if t[-1]-t[0]<14:
        return unknown
    raw = [logs[i] for i in active]
    keep = without_glitches(raw)
    trim_restart(t,raw,active,keep)
    ind = [i for i,v in enumerate(keep) if v]
    if len(ind)<9:
        return flat
    ct = [t[i] for i in ind]
    cy = [raw[i] for i in ind]
    x,y = bins(ct,cy)
    warm = max(6,bisect_left(t,t[0]+10))
    warm = min(warm,len(t)-1)
    start = bisect_left(x,t[warm])
    reference = y[:max(2,start)]
    base = median(reference)
    spread = median(abs(v-base) for v in reference)*1.4826
    strong = max(0.043,1.75*spread)
    weak = max(0.020,0.72*spread)
    smooth = [median(y[max(0,i-1):i+2]) for i in range(len(y))]
    raised = [v >= base+strong for v in smooth]
    width = max(0.65,(ct[-1]-ct[0])/320)
    i = 0
    while i < len(x):
        if not raised[i]:
            i += 1
            continue
        j = i+1
        while j<len(x) and (raised[j] or (j+1<len(x) and raised[j+1] and smooth[j]>=base+weak)):
            j += 1
        if j-i>=3 and x[j-1]-x[i]>=2.7:
            k=i
            while k>0 and x[i]-x[k-1]<=max(9,min(16,0.14*(x[-1]-x[0]))) and smooth[k-1]>=base+weak:
                k-=1
            first = bisect_left(ct,x[k]-0.5*width)
            while first+1<len(ct) and ct[first]<x[k] and cy[first]<base+weak:
                first+=1
            at=ind[min(first,len(ind)-1)]
            if at>=6 and t[at-1]-t[0]>=10 and len(t)-at>=7 and t[-1]-t[at]>=14:
                onset=bracket(times,active,active[at])
                end_start = bisect_left(x,x[-1]-max(4,0.23*(x[-1]-x[k])))
                end = median(y[end_start:])
                peak = max(smooth[i:j])
                if end-base <= 0.57*(peak-base) and peak-end>strong:
                    shelf = [x[q] for q in range(i,min(j,end_start))
                             if smooth[q] >= base+0.64*(peak-base)]
                    if len(shelf)>=3 and shelf[-1]-shelf[0]>=2.7 and x[-1]-shelf[-1]>=3:
                        return 'spike_recovery',onset
                if end-base >= max(strong*0.9,0.032):
                    boundary=x[-1]-max(6,0.39*(x[-1]-x[k]))
                    a=max(k,bisect_left(x,boundary))
                    b=bisect_left(x,boundary+(x[-1]-boundary)*0.53,a)
                    late_gain=median(y[b:])-median(y[a:b]) if b>a else 0
                    if late_gain > max(0.022,0.78*spread,0.065*(end-base)):
                        local = acceleration_anchor(x,y,k,base,spread,end)
                        if local is not None:
                            day,cut = local
                            p = bisect_left(ct,day-0.5*width)
                            while p+1<len(ct) and ct[p]<day+width and cy[p]<cut:
                                p+=1
                            q = ind[p]
                            if cy[p]>=cut and q>=at and len(t)-q>=7 and t[-1]-t[q]>=14:
                                onset=bracket(times,active,active[q])
                        return 'sustained_rise',onset
                    if persistent_step(x,y,k):
                        return 'step_stable',onset
        i=j
    if late_short(t,active,ct,cy,ind,base,spread):
        return unknown
    return flat


def main():
    src = Path(os.environ.get('MAKEFUN_INPUT_DIR', '/input'))
    dst = Path(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'))
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob('*.in')):
        with path.open(encoding='utf-8') as stream:
            data = json.loads(stream.readline())
        label, onset = infer(data['timestamps'], data['values'])
        answer = json.dumps({'label': label, 'onset_time': onset}, allow_nan=False)
        (dst/(path.stem + '.out')).write_text(answer + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
