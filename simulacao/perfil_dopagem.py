"""
Módulo: perfil_dopagem.py
Descrição: Definição dos perfis de dopagem (Doadores e Aceitadores) ao longo da célula.
           Suporta perfis constantes (Bulk), Gaussianos e Erfc (Difusão).
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from scipy.special import erfc

def perfil_dopagem_analitico(x_cm, tipo="pn", parametros=None):
    """
    Retorna as concentrações de dopantes Nd(x) e Na(x).
    
    Args:
        x_cm (float or array): Posição em cm.
        tipo (str): Tipo de junção ('pn', 'pin', 'bsf').
        parametros (dict): Dicionário com parâmetros físicos.
                           Ex: {'Nd_surf': 1e20, 'xj': 0.5e-4, 'Na_bulk': 1e16}
                           
    Returns:
        tuple: (Nd_array, Na_array) em cm^-3.
    """
    if parametros is None:
        # Padrão: Célula n+ p
        parametros = {
            'Nd_surf': 1e20, # Alta concentração na superfície (n+)
            'xj': 0.5e-4,    # Profundidade da junção 0.5 um
            'Na_bulk': 1e16  # Base p levemente dopada
        }
    
    Nd_surf = parametros.get('Nd_surf', 1e20)
    xj = parametros.get('xj', 0.5e-4) # cm
    Na_bulk = parametros.get('Na_bulk', 1e16)
    Na_bsf = parametros.get('Na_bsf', 1e19) # Campo BSF traseiro (p++)
    d_bsf = parametros.get('d_bsf', 2e-4) # Profundidade do BSF em cm (ex 2um)
    W = parametros.get('W', 0.02) # Espessura total padrão 200um
    
    x = np.array(x_cm)
    
    # Perfil n+ (Difusão Erfc ou Gaussiana)
    # n(x) = N_surf * erfc(x / L_diff)
    # Ajustar L_diff para que n(xj) = Na_bulk (definição de junção metalúrgica)
    # Na_bulk = N_surf * erfc(xj / L_diff) -> erfc(xj/L) = Na/Ns
    # L_diff = xj / inverfc(Na/Ns)
    
    # Aproximação Gaussiana é comum também: N(x) = Ns * exp(-x^2 / L^2)
    # Na = Ns * exp(-xj^2/L^2) -> -xj^2/L^2 = ln(Na/Ns) -> L = xj / sqrt(ln(Ns/Na))
    
    sigma = xj / np.sqrt(np.log(Nd_surf / Na_bulk))
    Nd = Nd_surf * np.exp(-(x**2) / (sigma**2))
    
    # Base p constante
    Na = np.full_like(x, Na_bulk)
    
    # Campo BSF traseiro (p++)
    # Difusão de Alumínio na face traseira (x perto de W)
    # N_bsf(x) = N_bsf_surf * exp(-(W-x)^2 / L_bsf^2)
    dist_back = W - x
    sigma_bsf = d_bsf / np.sqrt(np.log(Na_bsf / Na_bulk))
    Na_excess = Na_bsf * np.exp(-(dist_back**2) / (sigma_bsf**2))
    
    Na = Na + Na_excess
    
    return Nd, Na
