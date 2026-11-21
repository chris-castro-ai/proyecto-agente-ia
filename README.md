# Agente de búsqueda con adversario para carteras en cinco bolsas

Proyecto de la asignatura Inteligencia Artificial (Doctorado en IA, 2026).
Christopher Castro-Araya, ccastro@doctoradoia.cl

El agente reparte una cartera entre cinco índices (EE.UU., Europa, Japón, Brasil y Chile) y
cada día decide si rota. Para decidir arma un árbol expectiminimax (AIMA, cap. 5) donde el mercado
puede responder con alzas de volatilidad.

## Instalación

Requiere Python 3.12 y [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```
