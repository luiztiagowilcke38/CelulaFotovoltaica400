"""
Módulo: calculo_iv.py
Descrição: Simulação da curva J-V da célula fotovoltaica.
           Realiza uma varredura de tensão aplicada, resolve o sistema e calcula a corrente total.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .solver_sistema import resolver_sistema_completo
from .correntes import calcular_correntes

def calcular_curva_iv(x_nodes, Nd, Na, G_opt, temperatura=300, v_start=0.0, v_end=0.7, steps=15):
    """
    Calcula a curva J-V.
    
    Args:
        x_nodes, Nd, Na, G_opt: Parâmetros do dispositivo.
        temperatura: T (K).
        v_start, v_end: Faixa de varredura de tensão (V).
        steps: Número de pontos.
        
    Returns:
        tuple: (V_array, J_array, P_array, solutions_dict)
               solutions_dict contém psi, n, p para cada V (para plotagem posterior).
    """
    V_array = np.linspace(v_start, v_end, steps)
    J_array = []
    
    solutions = {}
    
    print(f"Iniciando varredura IV de {v_start}V a {v_end}V em {steps} passos...")
    
    for i, V in enumerate(V_array):
        print(f"Simulando ponto {i+1}/{steps}: V = {V:.3f} V")
        
        # Resolver sistema
        # Para melhorar convergência, usar solução anterior como chute?
        # TODO: Implementar warm start na próxima versão
        
        try:
            psi, n, p = resolver_sistema_completo(x_nodes, Nd, Na, G_opt, V_aplicado=V, temperatura=temperatura)
            
            # Calcular correntes
            Jn, Jp, Jtot = calcular_correntes(x_nodes, psi, n, p, Nd, Na, temperatura)
            
            # Corrente total média (conservação deve manter J constante, mas numericamente varia levemente)
            # Pegar valor nos terminais ou média
            J_medio = np.mean(Jtot)
            J_array.append(J_medio)
            
            solutions[V] = {'psi': psi, 'n': n, 'p': p, 'Jn': Jn, 'Jp': Jp, 'Jtot': Jtot}
            
        except Exception as e:
            print(f"Erro na simulação em V={V}: {e}")
            J_array.append(np.nan)
            
    J_array = np.array(J_array)
    P_array = J_array * V_array # Potência (W/cm^2)
    
    return V_array, J_array, P_array, solutions
