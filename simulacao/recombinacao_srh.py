"""
Módulo: recombinacao_srh.py
Descrição: Cálculo da taxa de recombinação Shockley-Read-Hall (SRH) assistida por defeitos (traps).
           U_SRH = (np - ni^2) / (tau_p * (n + n1) + tau_n * (p + p1))
           Onde n1, p1 são parâmetros estatísticos do nível de trap.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import CONSTANTE_BOLTZMANN, JOULE_PARA_EV

def recombinacao_srh(n, p, ni, tau_n0, tau_p0, Et=0.0, temperatura=300):
    """
    Calcula Taxa de Recombinação SRH.
    
    Args:
        n (float): Concentração de elétrons (cm^-3).
        p (float): Concentração de buracos (cm^-3).
        ni (float): Concentração intrínseca (cm^-3).
        tau_n0 (float): Tempo de vida de captura de elétrons (s).
        tau_p0 (float): Tempo de vida de captura de buracos (s).
        Et (float): Nível de energia do trap em relação ao nível intrínseco Ei (eV).
                    Et > 0 acima de Ei (perto de Ec). Et < 0 abaixo de Ei.
                    Padrão 0.0 (meio do gap -> recombinação mais eficiente).
        temperatura (float): Temperatura em K.
        
    Returns:
        float: Taxa U_SRH (cm^-3 s^-1).
    """
    
    # Energia térmica
    kt_ev = (CONSTANTE_BOLTZMANN * temperatura) * JOULE_PARA_EV
    
    # Parâmetros n1 e p1
    # n1 = ni * exp((Et - Ei)/kT) -> ni * exp(Et_rel / kT)
    # p1 = ni * exp((Ei - Et)/kT) -> ni * exp(-Et_rel / kT)
    
    # Para simplicidade, assumindo Et relativo a Ei
    n1 = ni * np.exp(Et / kt_ev)
    p1 = ni * np.exp(-Et / kt_ev)
    
    numerador = (n * p - ni**2)
    denominador = tau_p0 * (n + n1) + tau_n0 * (p + p1)
    
    # Evitar divisão por zero se n, p, tau forem muito pequenos (improvável com ni)
    if np.any(denominador == 0):
        return 0.0
        
    return numerador / denominador
