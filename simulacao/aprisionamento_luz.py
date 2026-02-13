"""
Módulo: aprisionamento_luz.py
Descrição: Modelagem de efeitos de aprisionamento de luz (Light Trapping).
           Calcula o aumento do caminho óptico efetivo devido à texturização e reflexão interna.
           Baseado no limite de Yablonovitch (4n^2).
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .reflexao_superficie import indice_refracao_si

def fator_caminho_optico(lambdas_m, espessura_cm, tipo="texturizado"):
    """
    Retorna o fator de aumento do caminho óptico Z(lambda).
    
    Args:
        lambdas_m (array): Lambda em metros.
        espessura_cm (float): Espessura da célula em cm.
        tipo (str): 'plano', 'texturizado', 'lambertiano'.
        
    Returns:
        array: Fator Z (adimensional).
    """
    if tipo == "plano":
        return np.ones_like(lambdas_m)
        
    # Índice de refração real n
    n_complex = indice_refracao_si(lambdas_m)
    n_real = np.real(n_complex)
    
    if tipo == "texturizado":
        # Texturização piramidal típica aumenta caminho médio
        # Raio de luz entra em ângulo, reflete na face traseira...
        # Aprox ~ 1.7x a 2x para passagem única, mas com reflexão interna total...
        # Vamos usar um modelo simplificado onde Z varia com a absorção fraca.
        # Em absorção forte (UV/Vis), Z~1 (absorve logo na superfície).
        # Em absorção fraca (IR), Z tende a 4n^2.
        
        # Limite Yablonovitch 4n^2
        limit_yab = 4 * n_real**2
        return limit_yab 
        
    elif tipo == "lambertiano":
        return 4 * n_real**2
        
    return np.ones_like(lambdas_m)

def reflectancia_traseira_efetiva(lambdas_m, tipo="padrao"):
    """
    Retorna a refletividade da face traseira (R_b).
    """
    if tipo == "padrao":
        # Alumínio BSF ~ 60-70%
        return 0.7 * np.ones_like(lambdas_m)
    elif tipo == "passivado":
        # PERC/PERL ~ 95%
        return 0.95 * np.ones_like(lambdas_m)
        
    return 0.0 # Sem refletor
