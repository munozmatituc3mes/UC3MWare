# Clases de Agregación para Aprendizaje Federado

Este módulo implementa distintas **estrategias de agregación de pesos** utilizadas en aprendizaje federado.  
Permite combinar de manera flexible los parámetros de modelos entrenados en clientes distribuidos.

---

## Descripción general

La agregación es el proceso mediante el cual el servidor central recibe los pesos entrenados de múltiples clientes y los combina en un solo modelo global.  
Dependiendo del caso de uso, se pueden usar distintos métodos de agregación:

- **Promedio simple**: todos los clientes aportan el mismo peso.
- **Agregación ponderada**: cada cliente contribuye proporcionalmente según un peso asignado (ej. cantidad de datos).

---

## Uso en servidor federado

El servidor puede integrar estas clases para manejar la agregación de los pesos que recibe de los clientes.

## Ejecución

Este módulo no necesita ejecución. Las clases se importan y se usan dentro de otro programa, por ejemplo en el servidor federado:
python serverMiddleware.py

