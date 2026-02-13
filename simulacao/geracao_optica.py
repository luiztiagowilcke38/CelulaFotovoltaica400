"""
Módulo: geracao_optica.py
Descrição: Cálculo da taxa de geração óptica de pares elétron-buraco G(x) ao longo da profundidade da célula.
           Considera o espectro solar, absorção dependente de lambda, reflexão superficial e múltiplas reflexões internas.
           Utiliza a solução analítica para geração óptica em uma lâmina com reflexão traseira.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import EV_PARA_JOULE
from .espectro_solar import gerar_espectro_am15
from .absorcao_optica import coeficiente_absorcao_si
from .reflexao_superficie import refletividade_arc
from .aprisionamento_luz import reflectancia_traseira_efetiva

def calcular_geracao_optica(x_array_cm, espessura_cm, temperatura=300):
    """
    Calcula a taxa de geração total G(x) integrada sobre o espectro solar.
    
    Args:
        x_array_cm (array): Posições x (depth) em cm.
        espessura_cm (float): Espessura total da célula (W) em cm.
        temperatura (float): Temperatura em K.
        
    Returns:
        array: G(x) em cm^-3 s^-1.
    """
    # 1. Gerar espectro
    # Usar resolução moderada para integração
    lambdas, irradiancia = gerar_espectro_am15(num_pontos=200) # W/m^2/m
    
    # Converter irradiancia para fluxo de fótons Phi (fótons/cm^2/s/nm) ???
    # W/m^2/m -> J/s / m^2 / m
    # Cada fóton tem energia hc/lambda (J)
    # Fluxo = Irradiancia / (hc/lambda) -> fotons/s / m^2 / m
    hc = 1.98644586e-25 # J.m
    energia_foton_J = hc / lambdas
    
    fluxo_foton_m = irradiancia / energia_foton_J # fotons/m^2/s / m
    fluxo_foton_cm = fluxo_foton_m * 1e-4 * 1e-2 # fotons/cm^2/s / cm^-1 ??
    # A integral será d_lambda (m).
    # G(x) = Integral [ alpha * Phi_spectral(x, lambda) ] d_lambda
    
    # 2. Coeficientes Ópticos
    albphas = coeficiente_absorcao_si(lambdas, temperatura) # cm^-1
    R_front = refletividade_arc(lambdas) # 0-1
    R_back = reflectancia_traseira_efetiva(lambdas, tipo="passivado") # 0-1
    
    # Reflexão interna na face frontal (para luz voltando de dentro)
    # Aproximação simples: R_int ~ R_front (se ARC é otimizado para entrada, saída é similar)
    R_int = R_front 
    
    # 3. Integração sobre lambda para cada x
    G_x_total = np.zeros_like(x_array_cm)
    
    # Loop sobre comprimentos de onda
    # Phi_0(lambda) = Fluxo incidente * (1 - R_front)
    # Em cada lambda, temos um fluxo incidente e alpha específico.
    
    # Pré-cálculo de termos constantes em x para vetorização
    Phi_incidente = fluxo_foton_m # (1/m^3 s) se d_lambda for em m
    
    # Termo de transmissão múltipla
    # Denominador = 1 - R_back * R_int * exp(-2 * alpha * W)
    termo_denom = 1.0 - R_back * R_int * np.exp(-2.0 * albphas * espessura_cm)
    
    # Para vetorizar em x e lambda:
    # G(x, lambda) = alpha * Phi_0 * [ exp(-alpha*x) + R_back * exp(-alpha*(2W - x)) ] / Denom
    
    # Matrizes broadcasting: (N_lambda, 1) * (1, N_x)
    alphas_mat = albphas[:, np.newaxis]
    Phi_0_mat = (Phi_incidente * (1.0 - R_front))[:, np.newaxis]
    R_back_mat = R_back[:, np.newaxis]
    denom_mat = termo_denom[:, np.newaxis]
    
    x_mat = x_array_cm[np.newaxis, :]
    
    # Termos exponenciais
    exp_fwd = np.exp(-alphas_mat * x_mat)
    exp_bwd = np.exp(-alphas_mat * (2.0 * espessura_cm - x_mat))
    
    G_lambda_x = alphas_mat * Phi_0_mat * (exp_fwd + R_back_mat * exp_bwd) / denom_mat
    
    # Integral numérica em lambda (trapezoidal)
    G_x_total = np.trapz(G_lambda_x, lambdas, axis=0)
    
    # Conversão de unidades m^-2 para cm^-2
    # Fluxo em m^-2 s^-1. alpha em cm^-1.
    # Resultado atual: cm^-1 * m^-2.
    # Queremos cm^-3. Precisamos converter m^-2 para cm^-2 -> 1e-4.
    G_x_total_cm = G_x_total * 1e-4
    
    return G_x_total_cm
