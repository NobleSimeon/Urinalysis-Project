import cv2
import numpy as np
import math

def rgb_to_lab_vector(rgb_tuple):
    r, g, b = rgb_tuple
    arr = np.uint8([[[b, g, r]]])
    lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)[0,0].astype(float)
    return lab

def _deg2rad(deg):
    return deg * (math.pi / 180.0)

def _rad2deg(rad):
    return rad * (180.0 / math.pi)

def ciede2000(Lab_1, Lab_2):
    L1, a1, b1 = float(Lab_1[0]), float(Lab_1[1]), float(Lab_1[2])
    L2, a2, b2 = float(Lab_2[0]), float(Lab_2[1]), float(Lab_2[2])
    avg_L = 0.5*(L1+L2)
    C1 = math.sqrt(a1*a1 + b1*b1)
    C2 = math.sqrt(a2*a2 + b2*b2)
    avg_C = 0.5*(C1+C2)
    G = 0.5*(1 - math.sqrt((avg_C**7)/(avg_C**7 + 25**7)))
    a1p = (1+G)*a1
    a2p = (1+G)*a2
    C1p = math.sqrt(a1p*a1p + b1*b1)
    C2p = math.sqrt(a2p*a2p + b2*b2)
    h1p = math.atan2(b1, a1p) if C1p != 0 else 0.0
    h2p = math.atan2(b2, a2p) if C2p != 0 else 0.0
    if h1p < 0: h1p += 2*math.pi
    if h2p < 0: h2p += 2*math.pi
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = 0.0
    if C1p*C2p == 0:
        dhp = 0.0
    else:
        dh = h2p - h1p
        if abs(dh) <= math.pi:
            dhp = dh
        elif dh > math.pi:
            dhp = dh - 2*math.pi
        else:
            dhp = dh + 2*math.pi
    dHp = 2 * math.sqrt(C1p*C2p) * math.sin(dhp/2.0)
    avg_Lp = 0.5*(L1 + L2)
    avg_Cp = 0.5*(C1p + C2p)
    if C1p*C2p == 0:
        avg_hp = h1p + h2p
    else:
        dh = abs(h1p - h2p)
        if dh <= math.pi:
            avg_hp = 0.5*(h1p + h2p)
        else:
            if (h1p + h2p) < 2*math.pi:
                avg_hp = 0.5*(h1p + h2p + 2*math.pi)
            else:
                avg_hp = 0.5*(h1p + h2p - 2*math.pi)
    T = (1 - 0.17*math.cos(avg_hp - _deg2rad(30)) +
         0.24*math.cos(2*avg_hp) +
         0.32*math.cos(3*avg_hp + _deg2rad(6)) -
         0.20*math.cos(4*avg_hp - _deg2rad(63)))
    delta_ro = 30 * math.exp(-(((_rad2deg(avg_hp) - 275)/25.0)**2))
    RC = 2 * math.sqrt((avg_Cp**7)/(avg_Cp**7 + 25**7))
    SL = 1 + (0.015*((avg_Lp - 50)**2))/math.sqrt(20 + ((avg_Lp - 50)**2))
    SC = 1 + 0.045*avg_Cp
    SH = 1 + 0.015*avg_Cp*T
    RT = -math.sin(_deg2rad(2*delta_ro))*RC
    KL = KC = KH = 1.0
    deltaE = math.sqrt((dLp/(KL*SL))**2 + (dCp/(KC*SC))**2 + (dHp/(KH*SH))**2 + RT*(dCp/(KC*SC))*(dHp/(KH*SH)))
    return float(deltaE)