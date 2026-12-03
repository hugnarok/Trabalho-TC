# Trabalho de Teoria de Controle: Tema 1 (drone quadricóptero)

Código de simulação e verificação do relatório *Modelagem e Estabilização de um Drone Quadricóptero*.
Todos os resultados numéricos e figuras citados no relatório saem deste código.

## Requisitos

- Python 3.9+
- `numpy` e `matplotlib`

```bash
pip install numpy matplotlib
```

## Como rodar

```bash
python drone_controle.py          # roda todos os itens e gera as figuras em figs/
python drone_controle.py 17       # roda só o item indicado (ex.: 5, 7, 9, 10, 11, 13, 17, 19, 20, 21)
python drone_controle.py pi17     # itens do PI (pi17, pi19, pi20, pi21)
```

A pasta `figs/` é criada automaticamente. Os resultados são impressos no terminal.

## Mapa item do relatório → função

| Item | Função | Conteúdo |
|------|--------|----------|
| 5 | `item5` | Resposta da planta \(G(s)=40/s^2\) ao degrau de torque |
| 6 e 7 | `item7` | Equação característica \(s^2+40K=0\) e Routh–Hurwitz |
| 9 | `item9` | Frequência natural, amortecimento e período para \(K\) |
| 10 | `item10` | Erro com perturbação e limites de ganho |
| 11 | `item11` | LGR do controlador proporcional e região desejada |
| 13 a 15 | `item13` | Resposta ao degrau de \(10^\circ\) com controlador P |
| 17 e 18 | `item17` | Sintonia do PD por alocação de polos |
| 19 | `item19` | LGR do sistema compensado com PD |
| 21 | `item21` | Diagrama de Bode e margens |
| 20, 22, 23 e 24 | `item20_24` | Resposta, torque, perturbação e limitação do PD |
| 17 e 18 (PI) | `pi17` | Função de transferência, Routh–Hurwitz e tentativa de sintonia do PI |
| 19 (PI) | `pi19` | LGR do sistema compensado com PI |
| 21 (PI) | `pi21` | Diagrama de Bode do PI e margens (não aplicáveis) |
| 20, 22, 23 e 24 (PI) | `pi20` | Resposta, torque e divergência do PI, com e sem saturação |
| 17 e 18 (PID) | `pid17` | Função de transferência, Routh, alocação de polos e busca de sintonia |
| 19 (PID) | `pid19` | LGR do sistema compensado com PID |
| 20 e 22 (PID) | `pid20` | Resposta ao degrau e torque do PID |
| 21 (PID) | `pid21` | Diagrama de Bode e margens do PID |
| 23 (PID) | `pid23` | Rejeição da perturbação de 0,05 N·m |
| 24 (PID) | `pid24` | Limitações: par dominante com ζ ≤ 1 e sensibilidade à inércia |
| 25 | `pid25` | Tabela comparativa dos quatro controladores |
| 26 | `pid26` | Respostas dos quatro controladores em um mesmo gráfico |
| 27 | `pid27` | Comportamento diante da perturbação |

## Modelo

Planta de pitch, com \(J=0{,}025\) kg·m² e \(G(s)=\Theta(s)/T_c(s)=1/(Js^2)=40/s^2\).
Em malha fechada, o controlador PD atua como

\[
\tau_c = K_p\,(\theta_{ref}-\theta) - K_d\,\dot\theta,
\qquad
J\ddot\theta = \tau_c + \tau_d(t),
\]

com \(\tau_d=0{,}05\) N·m de \(t=4\) s a \(t=10\) s, conforme o enunciado.
A simulação usa Runge–Kutta de 4ª ordem.

## Projeto adotado

- PD: \(\omega_n = 5\) rad/s e \(\zeta = 0{,}7\), o que dá \(K_p = 0{,}625\) N·m/rad e \(K_d = 0{,}175\) N·m·s/rad.
- Ganho alternativo para erro de perturbação \(\le 0{,}5^\circ\): \(K_p = 5{,}73\) N·m/rad.
