"""
Módulo: calculo_eficiencia.py
Descrição: Extração dos parâmetros de desempenho da célula fotovoltaica (Voc, Jsc, FF, Eficiência) a partir da curva J-V.
Autor: Luiz Tiago Wilcke
"""

import numpy as np

def extrair_parametros_iv(V_array, J_array, P_array):
    """
    Extrai parâmetros da curva J-V.
    Assumindo J < 0 para geração (convenção fotovoltaica com J saindo pelo contato n).
    Ou J > 0 em quadrante de potência ativa?
    Geralmente plotamos J x V no quarto quadrante. J < 0, V > 0.
    Ou invertemos J para ser J_gen.
    
    Args:
        V_array (array): Tensão (V).
        J_array (array): Densidade de corrente (A/cm^2).
        P_array (array): Densidade de potência (W/cm^2).
        
    Returns:
        dict: {
            'Voc': Tensão de circuito aberto (V),
            'Jsc': Densidade de corrente de curto-circuito (A/cm^2),
            'Pmax': Potência máxima (W/cm^2),
            'Vmp': Tensão de máxima potência (V),
            'Jmp': Corrente de máxima potência (A/cm^2),
            'FF': Fator de preenchimento (%),
            'Eta': Eficiência (%)
        }
    """
    # 1. Jsc (V=0)
    # Se V=0 estiver no array, pegamos direto. Senão interpolamos.
    # Assumindo J negativo (gen). Jsc = -J(0).
    Jsc = -np.interp(0.0, V_array, J_array)
    
    # 2. Voc (J=0)
    # Interpolar onde J cruza zero.
    # J geralmente vai de negativo para positivo.
    # Encontrar índices onde troca de sinal.
    idx_cross = np.where(np.diff(np.sign(J_array)))[0]
    if len(idx_cross) > 0:
        idx = idx_cross[0]
        # Interpolação linear entre idx e idx+1
        # V = V1 + (0 - J1) * (V2 - V1) / (J2 - J1)
        J1, J2 = J_array[idx], J_array[idx+1]
        V1, V2 = V_array[idx], V_array[idx+1]
        Voc = V1 + (0.0 - J1) * (V2 - V1) / (J2 - J1)
    else:
        Voc = V_array[-1] # Não cruzou zero, extrapolação ou limite
    
    # 3. Pmax
    # Potência gerada = V * (-J). Queremos maximizar isso.
    # P_array calculado como J*V. Se J < 0, P < 0 (geração).
    # Pmax = min(P_array) em valor absoluto.
    P_gen = -P_array # Potência de geração positiva
    idx_max = np.argmax(P_gen)
    Pmax = P_gen[idx_max]
    Vmp = V_array[idx_max]
    Jmp = -J_array[idx_max] # J correspondente (magnitude)
    
    # 4. FF e Eficiência
    # FF = Pmax / (Voc * Jsc)
    FF = (Pmax / (Voc * Jsc)) * 100.0 if (Voc*Jsc) > 0 else 0.0
    
    # Eficiência = Pmax / Pin
    # Pin = 0.1 W/cm^2 (1000 W/m^2 AM1.5G)
    Pin = 0.1
    Eta = (Pmax / Pin) * 100.0
    
    return {
        'Voc': Voc,
        'Jsc': Jsc,
        'Pmax': Pmax,
        'Vmp': Vmp,
        'Jmp': Jmp,
        'FF': FF,
        'Eta': Eta
    }
