"""
Módulo: reflexao_superficie.py
Descrição: Cálculo da refletividade da superfície frontal da célula solar.
           Implementa o Método da Matriz de Transferência (TMM) para simular camadas antirreflexo (ARC),
           como Nitreto de Silício (SiNx) sobre Silício.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import VELOCIDADE_LUZ_VACUO

NA_VACUO = 1.0

def indice_refracao_sin(lambdas_m):
    """
    Retorna o índice de refração complexo do Nitreto de Silício (SiNx).
    Modelo de Cauchy simplificado para n e k~0.
    
    Args:
        lambdas_m (array): Lambda em metros.
        
    Returns:
        array: n + ik
    """
    l_um = lambdas_m * 1e6
    # Si3N4 típico: n ~ 2.05
    n = 2.05 + 0.05 / (l_um**2) # Dispersão normal
    k = 1e-4 * np.ones_like(l_um) # Absorção muito baixa
    return n + 1j * k

def indice_refracao_si(lambdas_m):
    """
    Retorna o índice de refração complexo do Silício (Si).
    Modelo de Jellison & Modine ou interpolação de dados experimentais.
    
    Args:
        lambdas_m (array): Lambda em metros.
        
    Returns:
        array: n + ik
    """
    l_um = lambdas_m * 1e6
    # Ajuste polinomial para n (parte real) na região visível/IR do Si
    # Green 2008 data approx
    # n varia de ~3.4 a ~6
    n = 3.4 + 0.2 / (l_um**2 - 0.1) # Modelo toy ajustado
    
    # k (parte imaginária) relacionado à absorção alpha
    # alpha = 4 * pi * k / lambda  => k = alpha * lambda / (4 * pi)
    # Importar alpha aqui criaria dependência circular se absorcao usa indice.
    # Vamos usar uma aproximação independente para refletividade
    k = 0.01 * np.exp(1/l_um) # Aprox grosseira apenas para fase
    
    return n + 1j * k

def refletividade_arc(lambdas_m, espessura_arc=75e-9):
    """
    Calcula a refletividade R(lambda) para uma camada de ARC sobre Si.
    Ar -> ARC (d) -> Si
    
    Args:
        lambdas_m (array): Comprimentos de onda em metros.
        espessura_arc (float): Espessura do ARC em metros (padrão 75nm para otimizar 600nm).
        
    Returns:
        array: Refletividade R (0 a 1).
    """
    n0 = 1.0 # Ar
    n1 = indice_refracao_sin(lambdas_m) # ARC
    n2 = indice_refracao_si(lambdas_m) # Si Substrato
    
    # Coeficientes de Fresnel para incidência normal
    # r_jk = (nj - nk) / (nj + nk)
    r01 = (n0 - n1) / (n0 + n1)
    r12 = (n1 - n2) / (n1 + n2)
    
    # Fase acumulada na camada 1
    # delta = 2 * pi * n1 * d / lambda
    delta = (2 * np.pi * n1 * espessura_arc) / lambdas_m
    
    # Refletividade total (amplitude complexa)
    # r_tot = (r01 + r12 * exp(-2i * delta)) / (1 + r01 * r12 * exp(-2i * delta))
    termo_fase = np.exp(-2j * delta)
    r_tot = (r01 + r12 * termo_fase) / (1.0 + r01 * r12 * termo_fase)
    
    # R = |r_tot|^2
    R = np.abs(r_tot)**2
    
    return R
