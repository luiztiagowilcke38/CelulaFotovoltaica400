"""
Módulo: bandas_energia.py
Descrição: Modelagem da estrutura de bandas de energia do Silício, incluindo dependência da temperatura (Varshni)
           e estreitamento do bandgap (Bandgap Narrowing - BGN) devido à alta dopagem.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import EV_PARA_JOULE

# Parâmetros de Varshni para o Silício (Green, 1990)
EG_0 = 1.166  # eV (Bandgap a 0K)
ALPHA_VARSHNI = 4.73e-4  # eV/K
BETA_VARSHNI = 636.0  # K

def bandgap_intrinsico(temperatura):
    """
    Calcula o bandgap intrínseco do Silício em função da temperatura usando a equação de Varshni.
    
    Args:
        temperatura (float): Temperatura em Kelvin.
        
    Returns:
        float: Bandgap em eV.
    """
    eg_t = EG_0 - (ALPHA_VARSHNI * temperatura**2) / (temperatura + BETA_VARSHNI)
    return eg_t

def estreitamento_bandgap_slotboom(dopagem_total):
    """
    Calcula o estreitamento do bandgap (BGN) induzido por dopagem usando o modelo de Slotboom-de Graaff.
    
    Args:
        dopagem_total (float): Concentração total de impurezas (N_A + N_D) em cm^-3.
        
    Returns:
        float: Redução do bandgap (Delta Eg) em eV.
    """
    # Constantes do modelo Slotboom (1976)
    V1 = 6.92e-3  # eV
    N0 = 1.3e17   # cm^-3
    C = 0.5
    
    # Verifica se a dopagem é baixa para evitar erros de log de zero, embora o modelo física seja para alta dopagem
    if dopagem_total < 1e15:
        return 0.0
        
    delta_eg = V1 * (np.log(dopagem_total / N0) + np.sqrt((np.log(dopagem_total / N0))**2 + C))
    return delta_eg

def bandgap_efetivo(temperatura, dopagem_total):
    """
    Calcula o bandgap efetivo considerando temperatura e BGN.
    
    Args:
        temperatura (float): Temperatura em K.
        dopagem_total (float): Dopagem total em cm^-3.
        
    Returns:
        float: Bandgap efetivo em eV.
    """
    eg0 = bandgap_intrinsico(temperatura)
    deg = estreitamento_bandgap_slotboom(dopagem_total)
    return eg0 - deg

def afinidade_eletronica(temperatura):
    """
    Retorna a afinidade eletrônica do Silício (Chi).
    Assume-se fracamente dependente da temperatura em primeira aproximação, 
    mas ajustes finos podem ser feitos.
    
    Args:
        temperatura (float): Temperatura em K.
    
    Returns:
        float: Afinidade eletrônica em eV (~4.05 eV).
    """
    # Valor padrão a 300K
    CHI_SI = 4.05
    # Pequena correção térmica pode ser adicionada: dChi/dT ~ -alpha/2? (discutível na literatura)
    return CHI_SI
