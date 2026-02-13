"""
Módulo: absorcao_optica.py
Descrição: Cálculo do coeficiente de absorção óptica do Silício Cristalino (alpha).
           Utiliza modelos empíricos ajustados para cobrir transições diretas e indiretas.
           Baseado em dados de Green (2008).
           Considera dependência da temperature através do bandgap.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import VELOCIDADE_LUZ_VACUO, EV_PARA_JOULE
from .bandas_energia import bandgap_intrinsico

def coeficiente_absorcao_si(lambdas_m, temperatura=300):
    """
    Retorna o coeficiente de absorção alpha(lambda) para o Silício.
    
    Args:
        lambdas_m (array): Comprimentos de onda em metros.
        temperatura (float): Temperatura em K.
        
    Returns:
        array: Coeficientes de absorção em cm^-1.
    """
    # Converter para eV
    # E = hc / lambda
    hc_ev = 1.2398e-6 # eV.m
    energias_ev = hc_ev / lambdas_m
    
    # Bandgap atual
    Eg = bandgap_intrinsico(temperatura)
    
    # Modelo simplificado de absorção indireta + direta
    # Alpha_total = Alpha_indireta + Alpha_direta
    
    # 1. Absorção Indireta assistida por fônons
    # alpha_ind ~ A * (hnu - Eg + Ep)^2 ...
    # Para simplicidade e robustez, usaremos uma soma de osciladores ou ajuste paramétrico.
    # Ajuste paramétrico de Rajkanan (1979) ou similar é muito complexo.
    # Usaremos uma interpolação baseada em dados padrão log-log.
    
    # Pontos de controle (Green 2008 para 300K)
    # Lambda (nm) -> Alpha (cm^-1)
    # 300nm -> 1e6
    # 400nm -> 1e5
    # 500nm -> 1e4
    # 700nm -> 2e3
    # 900nm -> 100
    # 1100nm -> 1e-2 (muito baixo perto do gap)
    
    # Se T muda, o espectro de absorção translada com o gap.
    # Delta Eg = Eg(300) - Eg(T). Espectro 'shift' em energia por Delta Eg.
    delta_eg = 1.12 - Eg # Se T > 300, Eg < 1.12, shift positivo (absorção aumenta para mesma lambda)
    
    energies_ref = np.array([4.5, 3.5, 3.0, 2.5, 2.0, 1.5, 1.2, 1.15, 1.1])
    alpha_ref = np.array([2e6, 1e6, 4e5, 1e5, 6e3, 8e2, 5e1, 1e0, 1e-2])
    
    # Log-interpolation
    log_E_ref = np.log10(energies_ref)
    log_alpha_ref = np.log10(alpha_ref)
    
    # Shift energies
    energies_shifted = energias_ev - delta_eg
    
    # Interpolação
    # Alpha = 0 se E < Eg
    alpha_interp = np.zeros_like(energias_ev)
    
    mask_valid = energies_shifted > 1.1 # Cutoff soft
    
    if np.any(mask_valid):
        # Usar numpy interp
        # Dados de referência devem estar ordenados crescentemente em X para interp
        # ref arrays estão decrescentes em energia (4.5 -> 1.1)
        # Inverter para interp
        log_alpha_out = np.interp(energies_shifted[mask_valid], 
                                  np.flip(energies_ref), 
                                  np.flip(log_alpha_ref),
                                  left=-5, right=6.5) # Extrapolação suave
        
        alpha_interp[mask_valid] = 10**log_alpha_out
    
    # Ajuste fino para altas energias (direta)
    # Transição direta em ~3.4 eV (Gamma)
    # O modelo interpolado já cobre isso com os dados de Green.
    
    return alpha_interp
