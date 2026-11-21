"""Prueba mínima: el paquete se instala e importa."""

import agente


def test_version_definida():
    assert agente.__version__
