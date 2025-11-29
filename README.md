* [Prototipo](https://creditbotml-bdm6fg6j.manus.space/)
* [Presentación](https://692a761e5e97e0f7a583da03--cozy-scone-6b88fb.netlify.app/)
# leadmarketing
# 📋 DOCUMENTO TÉCNICO COMPLETO - RETO DE MACHINE LEARNING
## Clasificación de riesgo crediticio según comportamiento de pagos con Machine Learning.

---

## 1. INTRODUCCIÓN

En este documento se presenta la propuesta técnica desarrollada en el marco de la actividad de retos empresariales para la Bootcamp. El equipo seleccionó uno de los retos propuestos con el fin de diseñar, desarrollar y validar una solución tecnológica innovadora.

El proyecto implementa un modelo predictivo basado en *Árbol de desiciones* con datos sintéticos de comportamiento de pagos y créditos en clientes potenciales.

---

## 2. INFORMACIÓN DEL EQUIPO

| Nombre del Integrante | Rol | Correo Institucional |
|----------------------|-----|---------------------|
| [Jason Coba ] | Industrial Engineer | [jay@institución.edu] |
| [Bladimir Coba] | Coordinador | [blady@institución.edu] |
| [Ariel Carvajal] | Instructor| [ariel@institución.edu] |
| [Madeline Mendoza ] | Instructor | [made@institución.edu] |
| [Belisario Azuero ] | Instructor | [beli@institución.edu] |

---

## 3. RETO SELECCIONADO

*Nombre del reto:* Clasificación de riesgo crediticio según comportamiento de pagos con Machine Learning.

*Empresa retadora:* Credit Bot

*Descripción breve del problema:*

La empresa enfrenta una cartera de más de 245 millones de dólares en mora. El equipo de ventas continúa generando nuevas órdenes de servicio para proyectos, incluso para clientes con un historial crediticio deficiente. Esto lleva a una cancelación de la deuda (write-off) después de 4 años para las deudas con más de 3 años en mora, resultando en pérdidas financieras significativas. Se requiere un modelo de Machine Learning para predecir el riesgo crediticio de los clientes y determinar si son buenos prospectos para nuevos proyectos o si se deben limitar las nuevas ventas.

### Pregunta Problema:

*¿De qué manera el comportamiento histórico de pagos y la antigüedad de las deudas morosas actuales de un cliente influyen en su probabilidad de convertirse en un riesgo crediticio (alto, medio, o bajo) y, por lo tanto, cómo se debe utilizar esta predicción para determinar si es viable o no autorizar la creación de nuevas órdenes de servicio para proyectos de instalación?*

#### Componentes de la Investigación:

1. Unidad de análisis: El Cliente actual de la empresa de servicios de seguridad (Fire, Intrusion, Access, Video) que solicita un nuevo proyecto o servicio.

2. Variable dependiente (objetivo): 
    - Riesgo_Crediticio (Variable categórica: 1 = Alto, 2 = Medio, 3 = Bajo)
    - Alternativa binaria para clasificación: Buen_Prospecto (0 = Alto Riesgo/No Aprobar, 1 = Bajo o Medio Riesgo/Aprobar)

3. Variables Independientes (predictoras):
    - Comportamiento_Pagos: Historial de cumplimiento o incumplimiento de pagos (porcentaje de pagos a tiempo, número de moras, etc.)
    - Dias_Abiertos_Deuda: Número de días que las deudas actuales del cliente se encuentran en mora.
    - Monto_Deuda_Actual: Monto total de la cartera actual en mora.
    - Antiguedad_Cliente_Años: Tiempo que el cliente ha estado activo con la empresa.
    - Tipo_Contrato_Actual: Tipo de servicio o proyecto activo (Instalación, Mantenimiento, Monitoreo).
    - Historial_Write_Off: Indicador binario si el cliente ha tenido deudas borradas (write-off) previamente.

4. Variables Extrañas (si las hay):
    - Estacionalidad de las solicitudes de proyectos (e.g., fin de año fiscal).
    - Cambios en las políticas internas de write-off o crédito de la empresa.
    - Factores macroeconómicos que afecten la liquidez del cliente (e.g., tasas de interés).
    - Actividad de la competencia en el sector de seguridad.

5. Variables propias de los individuos (si aplica):
    - ID_Cliente: Identificador único del cliente en el sistema.
    - Tipo_Cliente: Clasificación del cliente (Corporativo, Industrial, Residencial).
    - Sector_Empresarial: Industria a la que pertenece el cliente corporativo.

6. Unidad Temporal: 
    - Dataset histórico con un número de registros de clientes (e.g., 245 millones de dólares en cartera representa miles de clientes).
    - Período de análisis: Historial de pagos de los últimos 3 años (para cubrir el ciclo de write-off).

7. Espacio: 
    - Entorno de datos interno (CRM y Sistema de Cuentas por Cobrar).
    - Alcance: Geografía de la operación de la empresa (Nacional/Regional).

8. Tiempo:
    - Análisis retrospectivo para entrenar el modelo.
    - Predicción en tiempo real o casi real al momento de la solicitud de un nuevo proyecto/orden de servicio.

---

## 3.1. OBJETIVO SMART 🎯

*Objetivo Principal:*

Desarrollar y validar un modelo de Machine Learning de clasificación, basado en el algoritmo de Árbol de Decisiones (o el más preciso de los 7 evaluados), que prediga con al menos 95% de precisión el nivel de riesgo crediticio (Alto, Medio, o Bajo) de los clientes antes de aprobar nuevas órdenes de servicio, en un período de 8 semanas, con el fin de reducir la creación de cartera incobrable y minimizar las pérdidas por write-offs.

### Desglose SMART:

- S (Específico): Crear un modelo predictivo de riesgo crediticio para clientes que solicitan nuevos proyectos, utilizando el comportamiento histórico de pagos y la mora actual.
- M (Medible): Alcanzar la precisión del modelo principal (Árbol de Decisiones) de 100% (según lo observado) o mantener un mínimo de 95% en las pruebas de validación, y reducir la tasa de write-offs generados por nuevos proyectos.
- A (Alcanzable): Utilizar los datos históricos de pagos y las métricas de días abiertos de las deudas (variables relevantes) para entrenar el modelo.
- R (Relevante): Mitigar el riesgo financiero asociado a la cartera morosa de más de $245 millones de dólares, mejorando la rentabilidad de la unidad de negocio.
- T (Temporal): Implementación del prototipo funcional o demo en un plazo de 8 semanas.

### Objetivos Secundarios:

1. Identificar las métricas de mora (días abiertos de deuda, monto) que tienen mayor impacto en el riesgo crediticio.
2. Segmentar los clientes actuales en categorías de prioridad de venta (Riesgo Bajo = Venta Aprobada; Riesgo Alto = Venta Rechazada/Bloqueada).
3. Implementar una interfaz o mockup que muestre el resultado de la predicción de riesgo para el equipo de ventas.
4. Generar un reporte de benchmarking de los 7 modelos de regresión evaluados (destacando el Árbol de Decisiones).

---

## 4. REQUERIMIENTOS DEL SISTEMA

### 4.1. Requerimientos Funcionales para el Modelo de ML:

*RF-01: Carga y preprocesamiento de datos*
- El sistema debe cargar datasets con la información de *historial de pagos y días en mora* de los clientes.
- Debe manejar valores nulos mediante imputación con la *mediana* de las variables de mora.
- Debe detectar y corregir valores atípicos (outliers) en variables como *'Monto_Deuda_Actual'*.

*RF-02: Codificación de variables categóricas*
- El sistema debe transformar variables categóricas (e.g., *Tipo_Cliente, Tipo_Contrato_Actual) a formato numérico, idealmente mediante **One-Hot Encoding* para su uso en los modelos de clasificación.

*RF-03: Normalización de datos*
- Debe normalizar variables numéricas como *'Dias_Abiertos_Deuda'* y *'Monto_Deuda_Actual'* utilizando *MinMaxScaler* o *StandardScaler*.

*RF-04: División de datos*
- Debe dividir el dataset en conjunto de entrenamiento (70%) y prueba (30%), asegurando la *estratificación* para mantener la proporción de las clases de riesgo (Alto, Medio, Bajo).

*RF-05: Entrenamiento de modelos supervisados*
- El sistema debe entrenar los *siete modelos de regresión/clasificación* evaluados, destacando el elegido:
  1. *Árbol de Decisiones (Modelo Principal)*
  2. Naïve Bayes
  3. Support Vector Machine (SVM)
  4. k-Nearest Neighbors (KNN)
  5. Regresión Logística
  6. Regresión Lineal
  7. Regresión Lasso/Ridge (si aplica)

*RF-06: Entrenamiento de modelos no supervisados*
- El sistema debe aplicar al menos 2 técnicas no supervisadas:
  1. *K-Means* para segmentación de clientes en clusters de riesgo sin etiquetas previas.
  2. *PCA* (Análisis de Componentes Principales) para la visualización de los datos de alto riesgo.

*RF-07: Evaluación de modelos*
- Debe calcular métricas de rendimiento para *Clasificación Multiclase: **Accuracy (Precisión Global), Matriz de Confusión, y F1-Score (Macro o Weighted)*.
- Debe generar matriz de confusión para análisis de errores en las 3 clases de riesgo.
- Debe realizar *Validación Cruzada (Cross-Validation)* en el modelo de Árbol de Decisiones.

*RF-08: Predicción en tiempo real*
- El sistema debe aceptar los datos de un nuevo cliente prospecto y retornar la *Clase de Riesgo Crediticio* (Alto, Medio o Bajo).

*RF-09: Interpretabilidad del modelo*
- Debe mostrar la *Importancia de la Variable* (Feature Importance) para el modelo de Árbol de Decisiones (e.g., el número de días en mora es la más importante).
- Debe generar gráficos de análisis exploratorio (EDA).

*RF-10: Exportación del modelo*
- Debe permitir guardar el modelo de *Árbol de Decisiones* entrenado y los preprocesadores (*Scaler* y *Codificador) en formato **pickle* o *joblib* para su uso en la API.

---

### 4.2. Requerimientos No Funcionales para el Modelo de ML:

*RNF-01: Rendimiento*
- El modelo debe entrenar en menos de 5 minutos con el dataset histórico de clientes.
- Las predicciones individuales de riesgo crediticio deben ejecutarse en menos de *1 segundo* para el equipo de ventas.

*RNF-02: Precisión*
- El modelo principal debe alcanzar la precisión observada del *100%* (o un mínimo de *95%*) en el conjunto de prueba para la clasificación de riesgo.
- La precisión y el F1-Score deben ser superiores a *0.95*.

*RNF-03: Escalabilidad*
- El sistema debe ser capaz de procesar lotes de datos de clientes simultáneamente.
- Debe poder reentrenarse con datos de mora actualizados mensualmente sin pérdida de configuraciones.

*RNF-04: Reproducibilidad*
- Debe utilizar semillas aleatorias fijas (*random_state*) para garantizar que la construcción del Árbol de Decisiones sea reproducible.
- Debe documentar todos los hiperparámetros utilizados en el *Árbol de Decisiones*.

*RNF-05: Mantenibilidad*
- El código debe estar modularizado y bien documentado, separando la lógica de preprocesamiento, modelado y predicción.
- Debe utilizar notebooks Jupyter para la fase de Experimentación y Entrenamiento.

*RNF-06: Usabilidad*
- La interfaz web (*Mockup) debe ser intuitiva y mostrar el resultado de riesgo (Alto, Medio, Bajo*) de forma clara (e.g., con semáforos de color Rojo, Amarillo, Verde).
- Debe proporcionar visualizaciones claras de los resultados de la matriz de confusión.

*RNF-07: Disponibilidad*
- El servicio de predicción debe estar disponible 24/7 para consultas del equipo de ventas.
- Debe tener mecanismos de respaldo (*backup*) del modelo entrenado y de los datos históricos.

*RNF-08: Seguridad*
- Debe proteger los datos sensibles del comportamiento de pagos del cliente.
- Debe validar las entradas para evitar errores de formato o inyecciones de datos maliciosos.

*RNF-09: Compatibilidad*
- Debe funcionar en Python 3.8 o superior.
- Debe ser compatible con librerías estándar: *scikit-learn, **pandas, **numpy, **matplotlib/seaborn*.

*RNF-10: Documentación*
- Debe incluir documentación técnica completa del proceso de entrenamiento y despliegue.
- Debe tener una guía de uso para el equipo de ventas sobre cómo interpretar el resultado de riesgo.
