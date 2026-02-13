"""
Módulo: espectro_solar.py
Descrição: Geração do espectro solar padrão AM1.5G utilizando lei de Planck e modelos físicos de atenuação atmosférica.
           Normalizado para 1000 W/m².
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import (
    CONSTANTE_PLANCK, 
    VELOCIDADE_LUZ_VACUO, 
    CONSTANTE_BOLTZMANN
)

def gerar_espectro_am15(num_pontos=500, lambda_min=200e-9, lambda_max=4000e-9):
    """
    Gera o espectro AM1.5G (Global) baseado em modelos físicos aproximados.
    
    Args:
        num_pontos (int): Número de pontos discretos.
        lambda_min (float): Comprimento de onda mínimo (m).
        lambda_max (float): Comprimento de onda máximo (m).
        
    Returns:
        tuple: (lambdas, irradiancia_spectral)
               lambdas: Array de comprimentos de onda (m).
               irradiancia_spectral: Array de irradiância (W/m^2/m).
    """
    lambdas = np.linspace(lambda_min, lambda_max, num_pontos)
    
    # 1. Espectro de Corpo Negro do Sol (AM0 aprox.)
    T_sun = 5778.0
    R_sun = 6.96e8
    D_earth = 1.496e11
    fator_escala_geometrico = (R_sun / D_earth)**2
    
    # Lei de Planck: B(lambda, T) = (2hc^2 / lambda^5) * 1 / (exp(hc/lambda k T) - 1)
    const1 = 2 * CONSTANTE_PLANCK * VELOCIDADE_LUZ_VACUO**2
    const2 = (CONSTANTE_PLANCK * VELOCIDADE_LUZ_VACUO) / (CONSTANTE_BOLTZMANN * T_sun)
    
    term1 = const1 / (lambdas**5)
    term2 = np.exp(const2 / lambdas) - 1.0
    irradiancia_am0 = fator_escala_geometrico * (term1 / term2) # W/m^2/m
    
    # 2. Atenuação Atmosférica (Modelo Simplificado para AM1.5)
    # AM = 1 / cos(z) ~ 1.5 para z=48.19 graus
    AM = 1.5
    
    # Rayleigh Scattering (dispersão molecular)
    # Tr = exp(-0.008735 * lambda^-4.08 * m) (lambda em micra)
    l_um = lambdas * 1e6
    tau_rayleigh = 0.008735 * np.power(l_um, -4.08)
    T_rayleigh = np.exp(-tau_rayleigh * AM)
    
    # Aerosol Scattering (dispersão por partículas) - Angstrom exponent
    # Ta = exp(-beta * lambda^-alpha * m)
    beta = 0.1 # Turbidez
    alpha = 1.3 
    tau_aerosol = beta * np.power(l_um, -alpha)
    T_aerosol = np.exp(-tau_aerosol * AM)
    
    # Absorção de Gases (Ozônio, Vapor d'água, CO2 misturados simplificadamente)
    # Modelar bandas principais de absorção como gaussianas invertidas
    def absorcao_banda(centro_um, largura_um, profundidade):
        return 1.0 - profundidade * np.exp(-0.5 * ((l_um - centro_um) / largura_um)**2)

    T_gases = np.ones_like(lambdas)
    
    # Ozônio (UV)
    T_gases *= absorcao_banda(0.25, 0.05, 1.0) # Corte UV fortd
    T_gases *= absorcao_banda(0.60, 0.05, 0.1) # Banda Chappuis
    
    # H2O e CO2 (IR) - Principais bandas de absorção solar
    # 940nm, 1100nm, 1400nm, 1900nm, 2700nm
    T_gases *= absorcao_banda(0.94, 0.04, 0.8) # H2O
    T_gases *= absorcao_banda(1.13, 0.05, 0.6) # H2O
    T_gases *= absorcao_banda(1.38, 0.06, 0.95) # H2O/CO2
    T_gases *= absorcao_banda(1.90, 0.10, 0.98) # H2O/CO2
    T_gases *= absorcao_banda(2.60, 0.20, 0.80) # CO2
    
    # Combinação
    espectro_am15 = irradiancia_am0 * T_rayleigh * T_aerosol * T_gases
    
    # 3. Normalização para 1000 W/m^2 (Padrão AM1.5G)
    # Integrar espectro atual
    potencia_total_atual = np.trapz(espectro_am15, lambdas)
    fator_normalizacao = 1000.0 / potencia_total_atual
    
    espectro_final = espectro_am15 * fator_normalizacao
    
    return lambdas, espectro_final
