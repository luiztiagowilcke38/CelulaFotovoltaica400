"""
Módulo: concentracao_intrinseca.py
Descrição: Cálculo da concentração intrínseca (ni) considerando efeitos quânticos avançados,
           como o estreitamento do bandgap (BGN) e densidades efetivas dependentes de temperatura.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import CONSTANTE_BOLTZMANN, JOULE_PARA_EV
from .densidade_estados import densidade_estados_conducao, densidade_estados_valencia
from .bandas_energia import bandgap_efetivo, bandgap_intrinsico

def concentracao_intrinseca_ni(temperatura, dopagem_total=0.0):
    """
    Calcula a concentração intrínseca de portadores ni.
    ni = sqrt(Nc * Nv) * exp(-Eg_eff / 2kT)
    
    Args:
        temperatura (float): Temperatura em K.
        dopagem_total (float): Concentração total de impurezas (para BGN). Padrão 0.0 (intrínseco puro).
        
    Returns:
        float: ni em cm^-3.
    """
    # 1. Obter Nc e Nv precisos
    Nc = densidade_estados_conducao(temperatura)
    Nv = densidade_estados_valencia(temperatura)
    
    # 2. Obter Eg efetivo (com BGN se houver dopagem)
    # Se dopagem_total for 0, usa bandgap intrínseco.
    eg_eff = bandgap_efetivo(temperatura, dopagem_total)
    
    # 3. Energia térmica em eV
    kt_ev = (CONSTANTE_BOLTZMANN * temperatura) * JOULE_PARA_EV
    
    # 4. Cálculo de ni
    # n_i^2 = Nc * Nv * exp(-Eg / kT)
    # n_i = sqrt(Nc * Nv) * exp(-Eg / 2kT)
    
    termo_exponencial = np.exp(-eg_eff / (2 * kt_ev))
    ni = np.sqrt(Nc * Nv) * termo_exponencial
    
    return ni

def concentracao_intrinseca_eff(temperatura, n_dopante, p_dopante):
    """
    Calcula ni_eff considerando a dopagem local específica (Donor e Acceptor).
    Útil para regiões fortemente dopadas (emissor).
    
    Args:
        temperatura (float): Temperatura em K.
        n_dopante (float): Concentração de doadores Nd.
        p_dopante (float): Concentração de aceitadores Na.
        
    Returns:
        float: ni_eff em cm^-3.
    """
    dopagem_total = n_dopante + p_dopante
    return concentracao_intrinseca_ni(temperatura, dopagem_total)
