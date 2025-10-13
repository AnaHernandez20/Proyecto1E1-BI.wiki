# Analítica de textos Fondo de Poblaciones de las Naciones Unidas

En este proyecto se llevó a cabo analítica predictiva con el fin de intentar clasificar opiniones de la ciudadanía con los Objetivos de Desarrollo Sostenible (ODS). A continuación se documentan las distintas etapas que se llevaron en el proceso.

# Documentación del proceso de aprendizaje automático

Para esta etapa, se desarrolló un canvas model que buscaba mostar los objetivos y alcances del proyecto analítico. El canvas model desarrollado es el siguiente:

[Modelo Canvas de Proyecto 1: Analítica de textos (PDF)](https://raw.githubusercontent.com/AnaHernandez20/Proyecto1E1-BI/main/CanvasML%20v1.2.pdf
)

# Entendimiento y preparación de los datos

Se nos han compartido 2424 registros de opiniones ciudadanas sobre problemáticas sociales relacionadas con los Objetivos de Desarrollo Sostenible (ODS), etiquetados según 1 (Fin de la pobreza), 3 (Salud y bienestar) y 4 (Educación de calidad). 

El dataset está compuesto por dos columnas que describen las generalidades de una opinión ciudadana. Está la columna `textos`, la cual contiene la opinión de un ciudadano (en lenguaje natural, y además en el idioma español), claramente corresponde a texto. También encontramos la columna `labels`, la cual da una única clasificación a la opinión en cuestión, es una columna o variable numérica. 

<img width="636" height="658" alt="image" src="https://github.com/user-attachments/assets/28929c27-102a-496e-9e31-ad82d7246c73" />

La mayoría de las opiniones ciudadanas en el conjunto de datos pertenece al ODS 4, Educación de calidad (42.3%). Seguido, está ODS 3, Saluds y Bienestar (36.9%). Finalmente, el 20.8% de las opiniones pertenecen al ODS 1, Fin de la Pobreza. 


<img width="839" height="580" alt="image" src="https://github.com/user-attachments/assets/4b517c09-7ced-45d8-8347-1ea26cb2afa1" />

Conocemos que la longitud promedio de todas las opiniones sin distinción es de aproximadamente 683 caracteres, con un mínimo de 303 y un máximo de 1.492 caracteres. Ahora bien, la longitud promedio de las opiniones, clasificadas por ODS, es similar, siendo cercana a los 700 caracteres. 

<img width="884" height="561" alt="image" src="https://github.com/user-attachments/assets/2700acef-a40b-4bac-a21e-a0c5b840edee" />

Gracias al boxplot, sabemos que la mayoría de opiniones están entre los 500 y 800 caracteres, con algunos outliers o datos fuera de este rango, los cuales corresponden a texto más extensos, que van de 1200 caracteres hasta un poco más de 1400 caracteres. 

En general, los datos que tenemos tienen opiniones con extensión similar y hace posible dar un procesamiento coherente para ellas:
- La longitud de los textos se encuentra balanceada, mas no la cantidad de textos por ODS. 
- La cantidad de opiniones por ODS está desbalanceada. Claramente, hay muchas más opiniones de las ODS 4 y 3 en comparación con la ODS 1. De hecho, la ODS 1 tiene aproximadamente la mitad de datos que la ODS 4. Para la 1 hay 505 opiniones; para la 3, 894; para la 4, 1025. Esto debe tenerse en cuenta al revisar el desempeño de los modelos.

En cuanto a la calidad de los datos, encontramos los siguientes aspectos importantes:

- No hay valores nulos ni cadenas vacías en labels o textos.
- No hay duplicados parciales ni totales.
- Todos los datos tienen una única etiqueta.
- Todos los textos son str mientras que todos los labels son int.
- Solo hay labels 4,3,1.

Analizamos la cantidad de palabras por texto en promedio:

<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/2fff654f-4f97-497c-aad2-9b8325e423e5" />

Con esto podemos concluir que los datos cuentan con gran calidad y no es necesario completar valores faltantes o eliminar registros. Una vez se validó la calidad de los datos, es necesario empezar a procesar los textos de los ciudadanos. Para esto, se llevaron a cabo los siguientes pasos:

1. **Tokenización:** dividimos las frases o las oraciones en tokens (palabras)

Para la tokenización se utilizó la función `.split()` de los strings en python, de esta forma pasabamos de un texto a una lista de palabras. Una vez tokenizado, se hizo una limpieza de las palabras, es decir, se eliminaron mayúsculas, signos de puntuación y se pasaron los números a palabras.

2. **Lematización:** llevamos cada palabra o token a su base gramatical (comimos -> comer)

Para la lematización, se utilizó la librería `spacy` en su versión `es_core_news_sm`. 

3. **Normalización:** aplicamos la función que reduce ruido en los tokens para poder unificar el texto

Se retiraron `stopwords` y tildes para reducir la complejidad de los textos. En este caso, se utilizó `ltk` para la normalización y la remoción de `stopwords`.

Continuamos con el proceso de vectorización, que es el último paso en el preprocesamiento de textos. Este permite representar las palabras de una forma numérica, de forma que puedan ser procesados con los distintos modelos, pues no las comprenden como texto.

Vectorizar, en nuestro caso, lo podemos pensar como:
- Construir una matriz texto-término (cada palabra es un término).
- Usar TF-IDF, que nos dice que tan relevante es la palabra para describir ese texto (opinión).

Esto nos lleva a tener nuestros textos representados en valores numéricos, que pueden ser procesados por un modelo analítico.

# Modelado y evaluación

## Regresión logística-Ana María Hernández Lasso

**¿Qué es el modelo de regresión logística?**

La regresión logística es un modelo de aprendizaje supervisado que se utiliza para resolver problemas de clasificación, que es justo nuestro caso. Mientras que en la regresión lineal se busca predecir valores continuos, la regresión logística predice la probabilidad de pertenencia a una clase o categoría. 

De hecho, la regresión lineal justamente regresa un valor de los números reales, mientras que la regresión logística, al hablar de probabilidades, toma valores entre 0 y 1 teniendo en cuenta las variables explicativas.

En su forma más simple, la regresión logística se usa para clasificar entre dos categorías (binaria, como sí o no), pero puede extenderse a más clases, como las de la ODS: 1, 3 o 4. Esto lo hacemos con la función softmax, que ayuda a dar probabilidades a que una opinión pertenezca a cada una de las categorías y se queda con la más alta como predicción.

**Justificación de la elección**

He elegido un modelo de Regresión Logística por las siguientes razones:

1. La regresión logística justamente está destinada a predecir probabilidades de pertenecer a una clase, que es justo lo que necesitamos para poder conocer a qué categoría de ODS puede pertecener una noticia.

2. Funciona bien con alta dimensionalidad: 

- La dimensionalidad es el número de variables explicativas para cada dato. En este caso, como estamos trabajando con texto y para hacer vectorización aplicamos TF-IDF, cada palabra que sea única del vocabulario de todos los documentos (del corpus) se convirtió en una variable. Como vimos, tenemos 4905 términos, por lo que cada opinión ciudadana quedó representada como un vector de 4905 dimensiones. 

- El modelo de regresión logística funciona bien con alta dimensionalidad, de hecho es una opción que se acostumbra considerar al manejar TF-IDF, y puede aplicarse una técnica llamada regularización para evitar que el modelo "memorice" demasiado los datos de entrenamiento y no pueda generalizar la clasificación a nuevos casos, en caso de ser necesario (Van Otten, 2023). Así, hay solución para ese escenario. 

3. En la regresión logística, para cada palabra del vocabulario se asigna un coeficiente que dice cuánto la presencia de esa palabra influye en la probabilidad de que el texto pertenezca a una categoría (ODS 1, 3 o 4). Por ejemplo, el coeficiente de "escuela" podría ser alto y positivo para el tipo de ODS 4, que es sobre Educación de Calidad, lo que sube la probabilidad de que el documento sea clasificado en ese tipo. Esto es útil para nuestro caso, ya que cada ODS se puede relacionar con distintos términos clave (por ejemplo, pobreza con ODS 1, hospital con ODS 3, escuela con ODS 4), lo que facilita interpretar por qué el modelo asigna una opinión a determinada categoría. Además, este modelo permite ver los coeficientes y ver qué palabras tienen mayor coeficiente para cada clase. 

4. Este modelo puede manejar el desbalance de clases, pues recordemos que la ODS 1 tiene menos registros en comparación con los otros tipos. Esto es importante porque, si no se corrige, el modelo tendería a favorecer siempre a las clases con mayor cantidad de registros (ODS 3 y 4), clasificando mal la que tiene menos filas, y llegando a generar un sesgo, pues no se entrenó con los suficientes datos. La regresión logística lo puede manejar sin necesidad de producir opiniones genéricas para la ODS-1, esto lo explicaré a continuación:


**¿Cómo se maneja el desbalance de la cantidad de opiniones por ODS?**

El desbalance se usa con el parámetro `class_weight="balanced"` en la implementación de la regresión logística. Funciona así:

- El modelo ajusta el peso de cada clase, es decir, que las clases con menos registros “valen” más durante el entrenamiento, por eso un error en ellas “pesa” más; mientras que las clases con más registros “valen” menos, y sus errores cuentan menos.

- Por ejemplo, si durante la etapa de entreno el modelo se equivoca con una opinión que realmente era de ODS 1, que no tiene tanto registros, y la clasifica en otra categoría de ODS, ese error tiene un peso mayor que si el error fuera en una opinión de ODS 4. Esto permite que el modelo aprenda a prestar más atención a la clase con menos ejemplos y balancee su aprendizaje. De alguna manera, hace que el peso de los errores (catalogar mal opiniones) sea equitativo según la cantidad de registros por cada tipo. 

- Básicamente, en el entrenamiento un error en ODS de tipo 1 podría contarse como “2 puntos” y uno en ODS de tipo 4 como “1 punto”, lo que se equilibra teniendo en cuenta la cantidad de registros por ODS, y así el modelo va aprendiendo.

- OJO: Esto solo pasa en la etapa de entrenamiento. Durante etapas como test o en su uso real, el modelo ya aprendió con esos ajustes y ahora trata a todos los errores por igual. Solo que gracias al balance que hizo en el entrenamiento, el modelo predice mejor clases minoritarias.

**Fuentes**
- DATAtab - Español. (2023, octubre). Regresión Logística [Fácilmente explicable] [Video]. YouTube. https://www.youtube.com/watch?v=mjbWGx6Xgvg
- Van Otten, N. (2023, febrero 22). How to implement logistic regression text classification in Python with Scikit-learn and PyTorch. Spot Intelligence. https://spotintelligence.com/2023/02/22/logistic-regression-text-classification-python

## Red Neuronal - William Bayona Vergara

**¿Qué es una Red Neuronal Artificial?**

Una red neuronal artificial (RNA) es un modelo computacional inspirado en el funcionamiento de las neuronas del cerebro humano. Basicamente esta compuesto por capas de diferentes nodos (o neuronas) que reciben informacion y la transforman mediante funciones matematicas para entregar a futuras capas de neuronas.

Cada conexion entre neuronas tiene un peso asociado que indica la importancia de la señal, este es el parametro que mediante el entrenamiento se va ajustando para minimizar el error de las predicciones.

En un modelo de red neuronal simple, cada neurona se encarga de correr su propio modelo de regresion lineal, compuesto de los datos de entradas, pesos, un cesgo y una salida.

La formula se ve algo asi 

$$
y = \mathbf{w}^\top \mathbf{x} + b
$$

Donde:

𝑥 = vector de entrada (características)

𝑤 = pesos de la neurona

𝑏 = sesgo (bias)

𝑦 = salida de la neurona

Un modelo de red neuronal cuenta con una serie de hiperparametros que se deben estimar, y que de ellos depende la precision de los resultados. Algunos de dichos hiperparametros son:

- **Tasa de Aprendizaje:** Determina la velocidad con la cual el modelo ajusta sus parametros en cada iteracion. Con una alta TA el modelo se ajusta mas rapido pero puede ser inestable. Con una baja TA el modelo le toma mas tiempo y requiere de mas datos, pero aumenta la probabilidad de encontrar un minimo global o local.
- **Número de capas ocultas:** Determina la profundidad del modelo, lo que afecta su complejidad. Menos capas hacen un modelo mas simple y rapido, pero más capas permiten una mejor clasificación.
- **Número de neuronas por capa:** Determina la anchura del modelo. Más neuronas por capa permiten representar mejor relaciones complejas entre los datos.
- **Función de activación:** Como se explico anteriormente, en cada neurona se corre una regresion lineal; sin embargo para que la red aprenda de relaciones complejas es necesario incluir una funcion que introduzca no linealidad (La funcion de activación). Esto se incluye en cada neurona y se puede escoger entre varias funciones: Sigmoide, TanH, ReLu, Softmax, etc.
- **Número de epocas (Epochs):** Es la cantidad de veces que un modelo recorre todo su conjunto de datos durante el proceso de entrenamiento. Una alta cantidad de epocas puede mejorar el rendimiento pero tambien puede traer sobreajuste.
- **Tamaño de lote (Batch Size):** Es la cantidad de datos de entrenamiento que la red procesa antes de actualizar sus parametros. Un tamaño de lote pequeño ayuda a escapar de minimos locales, pero un tamaño de lote grande es mucho mas rapido.


**Justificación de la elección**

He elegido un modelo de Red Neuronal por las siguientes razones:

1. Tiene la capacidad de aprender relaciones complejas entre las distintas palabras y con la etiqueta de clasificación, por lo que se apunta que obtenga buenos resultados.

2. Existen articulos que comprueban la eficiencia de redes neuronales sobre otros modelos como SVM o Clasificacion Naive Bayes.

**¿Cómo se maneja el desbalance de la cantidad de opiniones por ODS?**

Segun Mateusz Buda, Maki Atsuto, Maciej A. Mazurowski (2018) el desequilibrio de clases influye perjudicialmente en el rendimiento de la clasificacion por redes neuronales. Por lo que vamos a proponer una solucion interesante al problema.

Vamos a realizar aumentacion de datos para balancear las clases; y lo realizaremos de la siguiente manera.

Basado en los datos actuales (ya tokenizados y limpiados) vamos a entrenar un Modelo de Cadenas de Markov, el cual captura la probabilidad de que una palabra siga a otra y permtie asi generar frases sinteticas manteniendo la coherencia del idioma.

Adicional a esto, vamos a usar un diccionario de sinonimos para reemplazar palabras clave (sustantitvos, verbos y adjetivos) con el fin de no generar overfitting sobre el modelo.

**Fuentes**
- IBM. (s. f.). Neural networks. IBM Think. Recuperado el 10 de septiembre de 2025, de https://www.ibm.com/think/topics/neural-networks
- IBM. (s. f.). Hyperparameter tuning. IBM Think. Recuperado el 10 de septiembre de 2025, de https://www.ibm.com/think/topics/hyperparameter-tuning
- Goodfellow, I., Bengio, Y., & Courville, A. (2018). Deep learning. Nature Methods, 15(8), 569. https://pubmed.ncbi.nlm.nih.gov/30092410/
- Stanford Online. (2018, 9 de julio). Introduction to neural networks and deep learning [Video]. YouTube. https://www.youtube.com/watch?v=E4WcBWuQQws

## KNN - Juan Sebastián Ardila López

El principio detrás de los métodos de vecinos más cercanos es encontrar un número predefinido de muestras de entrenamiento más cercanas en distancia al nuevo punto, y predecir la etiqueta a partir de estas. El número de muestras puede ser una constante definida por el usuario (aprendizaje k-nearest neighbor), o variar según la densidad local de los puntos (aprendizaje basado en radio). La distancia puede, en general, ser cualquier medida métrica: la distancia euclidiana estándar es la opción más común. Los métodos basados en vecinos se conocen como métodos de aprendizaje automático no generalizadores, ya que simplemente “recuerdan” todos sus datos de entrenamiento (posiblemente transformados en una estructura de indexación rápida como un Ball Tree o KD Tree).

Escogí el algoritmo de KNN teniendo en cuenta las siguientes razones:

1. Es un algoritmo clásico que permite llevar a cabo la clasificación de datos basado en comparar datos conocidos con los que cuenta semejanza.
2. KNN cuenta con múltiples hiperparametros que permiten ser ajustados para encontrar la mejor configuración posible que maximiza alguna métrica que deseemos mejorar. Algunos de estos hiperparametros son : 

- n_neighbors : corresponde a la cantidad de datos que vamos a tomar como vecinos para estimar a cual clase corresponde dicho dato. Por ejemplo, si tenemos 3 vecinos. Vamos a buscar los tres vecinos más cercanos y vamos a ver cual clase es mayoría en este caso. Siempre son números impares para que no haya empate entre clases binarias.
- weights : corresponde como pesar la influencia de los vecinos. Por ejemplo, ¿Solo vamos a seleccionar la clase basada en cual clase es mayoría ? ¿O vamos a ponderar cúal clase tiene menor distancia a los datos que estamos prediciendo?
- metric : Corresponde a formas de medir la distancia entre el punto de interés, por ejemplo, una distancia euclidiana (raiz de la suma de los cuadrados de la diferencia de cada parametro), manhatan (suma de los valores absolutos de la diferencia de cada parametro),  o coseno (compara la ortonormalidad de dos set de datos basado en sus parametros partiendo de la definición del producto punto).

3. Es un modelo de fácil interpretación, se puede describir ante el negocio que está haciendo el algoritmo.

4. El reentrenamiento repetitivo es sencillo, no tiene un gran costo computacional hacer ajustes al modelo y este es uno de los deseos del negocio (descrito en la entrega 2).

Fuentes:

* Scikit-learn developers. (2025). 1.6. Nearest Neighbors. scikit-learn. Recuperado el 11 de septiembre de 2025, de https://scikit-learn.org/stable/modules/neighbors.html

* Codigo Maquina. (2022, 7 de febrero). 3 Tipos de Distancias para Técnicas de Clustering con Python: Euclidiana, Chebyshev y Manhattan [Video]. YouTube. http://youtube.com/watch?v=1g49iwKrV-U

* Codigo Maquina. (2024, 11 de diciembre). Qué es la Similitud Coseno: Usos Prácticos en Machine Learning con Python [Video]. YouTube. https://www.youtube.com/watch?v=cPFaMiGk5J0

# Resultados

## Descripción de los resultados obtenidos

En esta sección analizaremos los resultados obtenidos por cada uno de los modelos

### Regresión logística

#### Matriz de confusión

<img width="662" height="455" alt="image" src="https://github.com/user-attachments/assets/dec9d7d5-6607-497a-82dd-523a71c7d9e1" />


#### Métricas

  | **precision** | **recall** | **f1-score** | **support**
-- | -- | -- | -- | --
1 | 0.962 | 0.911 | 0.936 | 56
3 | 0.941 | 1.000 | 0.970 | 80
4 | 0.981 | 0.963 | 0.972 | 107
  |   |   |   |  
accuracy |   |   | 0.963 | 243
macro avg | 0.961 | 0.958 | 0.959 | 243
weighted avg | 0.964 | 0.963 | 0.963 | 243

### Redes Neuronales
#### Matriz de confusión

<img width="694" height="455" alt="image" src="https://github.com/user-attachments/assets/348d1f0f-773b-4521-9d27-81ae52466fcb" />


#### Métricas

  | **precision** | **recall** | **f1-score** | **support**
-- | -- | -- | -- | --
1 | 0.980 | 0.857 | 0.914 | 56
3 | 0.920 | 1.000 | 0.958 | 80
4 | 0.972 | 0.972 | 0.972 | 107
  |   |   |   |  
accuracy |   |   | 0.955 | 243
macro avg | 0.957 | 0.943 | 0.948 | 243
weighted avg | 0.956 | 0.955 | 0.954 | 243


### KNN
#### Matriz de confusión

<img width="542" height="455" alt="image" src="https://github.com/user-attachments/assets/60e45fa2-dbe1-43a2-9b09-701055bf0080" />

#### Métricas

  | **precision** | **recall** | **f1-score** | **support**
-- | -- | -- | -- | --
1 | 0.962 | 0.911 | 0.936 | 56
3 | 0.939 | 0.963 | 0.951 | 80
4 | 0.944 | 0.953 | 0.949 | 107
  |   |   |   |  
accuracy |   |   | 0.947 | 243
macro avg | 0.949 | 0.942 | 0.945 | 243
weighted avg | 0.947 | 0.947 | 0.946 | 243


## Comparacion de Resultados

En esta etapa se evaluaron tres modelos (Regresión Logística, Red Neuronal y K-Nearest Neighbors – KNN) con el fin de clasificar opiniones de la comunidad en torno a los ODS priorizados:

- ODS 1: Fin de la pobreza
- ODS 3: Salud y bienestar
- ODS 4: Educación de calidad

Dado que las clases no están distribuidas de manera uniforme entre las categorías (tenemos desbalance de clases), el análisis se centra en métricas robustas como el f1-score.

1. **Regresión Logística**

- Macro F1: 0.959 (el más alto entre los modelos).

- ODS 1 (clase minoritaria): f1-score de 0.93, muy buen desempeño al reconocer opiniones relacionadas con pobreza.

- ODS 3 y 4: f1-score cercano a 0.97, lo que refleja una clasificación casi perfecta en estas clases.

- Se puede observar que este modelo logra un excelente balance entre las tres categorías, incluso en la menos representada.

2. **Red Neuronal**

- Macro F1: 0.955 (el más bajo).

- ODS 1 (clase minoritaria): f1-score de 0.91, presenta un poco de dificultad para identificar correctamente casos de pobreza, lo que es crítico al ser una problemática prioritaria.

- ODS 3 y 4: f1-score de 0.95–0.97 → buen rendimiento en clases más representadas.

- Este modelo en promedio tiene buen desempeño, y no se ven tan afectado por el desbalance de clases.

3. **K-Nearest Neighbors (KNN)**

- Macro F1: 0.945 (intermedio).

- ODS 1 (clase minoritaria): f1-score de 0.93, es sólido en la clase minoritaria, aunque ligeramente menor que Regresión Logística en las demás.

- ODS 3 y 4: f1-score ~0.95, es consistente y equilibrado.

- Este modelo es estable frente al desbalance, aunque menos eficiente en escalabilidad cuando crezca el volumen de datos debido a su alta complejidad computacional.

## Recomendación de Modelo

Se escoge **Regresión Logistica** como el modelo recomendado a utilizar, debido a que:
- Es el que tiene mejor equilibrio entre las tres categorías (alto macro F1).
- Tiene un excelente rendimiento en la clase minoritaria (ODS 1), la cual es importante para no invisibilizar opiniones sobre pobreza.
- A diferencia de los demas modelos, tiene una mayor y mas sencilla interpretabilidad, lo que permite explicar de manera transparente qué palabras o expresiones influyen en la clasificación.

Ya con respecto al negocio, se puede afirmar que este modelo:

- Permite clasificar automáticamente nuevas opiniones de la comunidad en relación con los ODS.
- Asegura que incluso problemáticas menos mencionadas (como la pobreza) sean correctamente identificadas.
- Facilita orientar decisiones estratégicas y priorizar recursos en las áreas más urgentes (pobreza, salud, educación), basándose en evidencia confiable y no necesariamente balanceada.


## Análisis de métricas ante el modelo seleccionado

**Interpretación de la matriz de confusión**
- Primero, hay que tener muy claro que la matriz de confusión es una tabla que compara las predicciones que hizo modelo con los tipos de ODS reales.
- Para la ODS 1, 96 predicciones se hicieron correctamente como ODS 1.
- Para la ODS 3, 174 predicciones se hicieron correctamente como ODS 3.
- Para la ODS 4, 201 predicciones se hicieron correctamente como ODS 4.

- Para la ODS 1, 4 casos fueron mal clasificados como ODS 3 y 1 caso fue mal clasificado como ODS 4.
- Para la ODS 3, 2 casos fueron mal clasificados como ODS 1 y 3 casos fueron mal clasificados como ODS 4.
- Para la ODS 4, 2 casos fueron mal clasificados como ODS 1 y 2 casos fueron mal clasificados como ODS 3.

**Falsos negativos**

Son los casos que sí eran de una clase, pero el modelo los negó, no los detectó y los puso como otra. Hubo 14 en total.

- Para la ODS 1, hubo 5 falsos negativos en total (4 se fueron a ODS 3 y 1 se fue a ODS 4).
- Para la ODS 3, hubo 5 falsos negativos en total (2 se fueron a ODS 1 y 3 se fueron a ODS 4).
- Para la ODS 4, hubo 4 falsos negativos en total (2 se fueron a ODS 1 y 2 se fueron a ODS 3).

**Falsos positivos**

Son los casos que no eran de la clase, pero el modelo los marcó como si lo fueran, los dejó pasar como tal. Hubo 14 en total.

- Para la ODS 1, hubo 4 falsos positivos en total (2 venían de ODS 3 y 2 de ODS 4).
- Para la ODS 3, hubo 6 falsos positivos en total (4 venían de ODS 1 y 2 de ODS 4).
- Para la ODS 4, hubo 4 falsos positivos en total (1 venía de ODS 1 y 3 de ODS 3).

**A concluir**
- La matriz de confusión es coherente con las métricas, ya que la mayoría de valores están en la diagonal, lo que quiere decir que la mayoría de predicciones fueron adecuadas.
- En total se dieron 14 errores y se clasificaron adecuadamente 471 casos. Es decir, el modelo alcanzó un 97.1% de acierto en el conjunto de prueba. Esto nos dice que hubo muy pocos fallos en la clasificación.

## Análisis de palabras identificadas

ODS 1 - Fin de la Pobreza 

<img width="636" height="350" alt="image" src="https://github.com/user-attachments/assets/653366f3-e11e-4396-a57f-72a299787c6d" />

**Palabras clave más representativas:** pobreza, pobre, ingreso, hogar, privación, social, protección, familia, empleo, transferencia.

Destacan términos directamente relacionados con las condiciones materiales básicas (ingreso, hogar, empleo), así como en la necesidad de mecanismos de apoyo (protección, transferencia).
También se observa una dimensión familiar y social (hogar, familia, social), lo que indica que la comunidad percibe la pobreza no solo como un problema económico, sino como un problema que afecta la estructura familiar y la conexion social.

**Posibles estrategias:**
- Impulsar programas de transferencias económicas y subsidios focalizados hacia los hogares más vulnerables.
- Crear estrategias de generación de empleo digno, que permitan aumentar los ingresos de forma sostenible en las familias.
- Diseñar campañas integrales que combinen apoyo económico con acompañamiento social y familiar.

ODS 3 -Salud y bienestar

<img width="636" height="350" alt="image" src="https://github.com/user-attachments/assets/8c730e2e-8f04-41fe-bd8c-20414aa604c2" />

**Palabras clave más representativas:** salud, atención, médico, paciente, enfermedad, hospital, tratamiento, mental, alcohol, mortalidad.

Se puede observar que se asocia salud con el acceso a atención médica (médico, hospital, tratamiento).
Tambien se priorizan enfermedades y su impacto en la vida cotidiana (enfermedad, mortalidad, cáncer).
Aparece tambien el tema de salud mental y el impacto de las adicciones (alcohol, droga), lo que muestra problemáticas sociales de fondo. (Notece que dentro de un contexto colombiano tambien se puede interpretar droga como "Medicina" sin embargo no se aclara si estos comentarios son necesariamente de un contexto exlcusivamente colombiano)

**Posibles estrategias:**
- Ampliar la cobertura de servicios médicos primarios y garantizar disponibilidad de medicamentos.
- Fortalecer programas de salud mental y prevención de adicciones, integrándolos a la atención comunitaria.
- Implementar campañas de prevención y educación en salud, enfocadas en enfermedades de alto impacto (cáncer, enfermedades crónicas).

ODS 4 - Educación de calidad

<img width="636" height="350" alt="image" src="https://github.com/user-attachments/assets/cc302d4c-83c3-4143-a58c-8077f1696b87" />

**Palabras clave más representativas:** educación, escuela, estudiante, docente, escolar, aprendizaje, profesor, enseñanza, formación.

Se observa que la comunidad identifica la educación principalmente a través de la escuela y el rol del docente.
Se destacan conceptos vinculados con el proceso de aprendizaje (habilidad, formación, enseñanza), lo que refleja preocupación por la calidad educativa.
Aparece tambien la educación superior (universidad, superior), indicando que la visión de la comunidad incluye también las oportunidades de acceso a niveles más altos de formación academica.

**Posibles estrategias:**
- Mejorar la infraestructura escolar y los recursos educativos, asegurando condiciones dignas de estudio.
- Implementar programas de capacitación docente, para fortalecer la enseñanza y las habilidades pedagógicas.
- Ampliar el acceso a educación superior y técnica como metodo de reducción de desigualdades.

## Conclusiones

De este analisis realizado se puede concluir que:

- El modelo permite identificar qué palabras y preocupaciones son más relevantes para la población en cada ODS. Esto asegura que las estrategias se diseñen desde las necesidades reales de la comunidad.
- Al detectar patrones recurrentes en las opiniones, la organización puede orientar recursos hacia los temas de mayor impacto para la comunidad, evitando sesgos y maximizando la efectividad de sus intervenciones.
- El modelo puede seguir procesando nuevas opiniones a futuro, permitiendo a la organización medir el efecto de sus políticas en el tiempo.
- Las nubes de palabras y rankings de términos facilitan transmitir los hallazgos a líderes comunitarios, responsables de políticas y ciudadanos de manera clara y visual.

## Predicciones datos de prueba

En el siguiente Excel se encuentran los datos de prueba junto a los labels predichos por el modelo:
[Datos Validacion](https://github.com/AnaHernandez20/Proyecto1E1-BI/blob/main/resultados_modelos_clasificacion_ODS.xlsx)


## Video análisis
[Video](https://youtu.be/qeVyKmC5JdM)

# Trabajo en equipo

## Roles de trabajo

Los roles de trabajo se distribuyeron de la siguiente forma:

1. Ana María Hernández Lasso: Líder de datos
2. William Andrés Bayona Vergara: Líder de negocio, Líder del proyecto
3. Juan Sebastián Ardila López: Líder de analítica

## Tiempo trabajado

En esta sección, cada uno de los integrantes del grupo reporta el tiempo dedicado al proyecto:

1. Ana María Hernández Lasso: 9 horas
2. William Andrés Bayona Vergara: 8 horas
3. Juan Sebastián Ardila López: 3-4 horas

## Uso de IA 

En esta sección, cada uno de los integrantes del grupo reporta el uso que le dio a IA's generativas para la construcción de este proyecto:

1. Ana María Hernández Lasso: Se empleó ChatGPT-5 para mejorar la redacción del Canvas, así como algunas oraciones de la explicación del modelo Regresión Logística y algunas frases de la presentación usada en el video. Además, se consultaron conceptos para comprender mejor el significado de las métricas del modelo. Finalmente, ayudó en la mejora de código de TF-IDF y Regresión Logística, sugiriendo ciertos parámetros e hiperparámetros que mejoraban estos procesos. Todas estas contribuciones fueron incorporadas en mi propio trabajo, verificando y ajustando los resultados para asegurar la coherencia del proyecto.
2. William Andrés Bayona Vergara: Se empleo ChatGPT-5 para mejorar la redaccion de los markdowns en el Jupyter notebook. Tambien al momento de definir los hiperparametros se solicito ayuda del modelo para entender que se debe tener en cuenta. Tambien se utilizo para explicaciones sobre el funcionamiento de la red neuronal.
3. Juan Sebastián Ardila López: Se utilizó Gemini 2.5 Pro para mejorar la redacción de markdowns en el jupyter notebook. Adicionalmente, se le solicitaron fuentes que arrojaran explicaciones sobre como funciona KNN, arrojando la documentación de sklearn y videos de divulgación científica. Por último, se consultó en esta misma IA cómo hacer un GridSearch para maximizar el desempeño de KNN en cuanto a F1-score basado en modificación de hiperparámetros, y adicionalmente solicitando información sobre los hiperparámetros a variar.

## Distribución de puntos

De acuerdo con los aportes realizados por cada uno de los integrantes del equipo y de común acuerdo, se distribuyeron cien puntos de la siguiente forma:

1. Ana María Hernández Lasso: 36 puntos
2. William Andrés Bayona Vergara: 36 puntos
3. Juan Sebastián Ardila López: 28 puntos


# Etapa 2 

## Documento Proyecto 1 - Analítica de Texto, Etapa 2

Documento final del proyecto:

[Ver PDF Etapa 2](https://github.com/AnaHernandez20/Proyecto1E1-BI/raw/main/Proyecto%201%20-%20Anal%C3%ADtica%20de%20textos.pdf)

## Link del video

Se desarrolló un video de 5 minutos (disponible en:[ https://www.youtube.com/watch?v=ZGbR7ZtI0ro](https://www.youtube.com/watch?v=ZGbR7ZtI0ro)) que simula la interacción de un Analista de Políticas Públicas del UNFPA con la aplicación web. El video demuestra el flujo de trabajo completo, mostrando cómo el analista puede priorizar recursos y gestionar el modelo. Concluye reflexionando sobre el impacto potencial en Colombia, agilizando la toma de decisiones y alineando políticas públicas con necesidades reales.

## Distribución de tareas

Ana María Hernández Lasso: Utilización de ChatGPT-5 como apoyo para fragmentos específicos de código (por ejemplo, la inclusión de la probabilidad asociada por clase), así como para la revisión del pipeline y los endpoints. Se empleó para mejorar la redacción.

Juan Sebastián Ardila López: Utilización del API de Open-AI con el modelo gpt-4o-mini para la generación de datos mediante prompting. Uso de Gemini 2.5 PRO para gráficas comparativas entre métricas de los modelos y corrección de errores menores de código.

William Bayona Vergara: Uso de Gemini 2.5 PRO para apoyo de codigo en la elaboración de componentes de la aplicación, recomendaciones de usabilidad. Mejoras en la redacción del guion del video.

## Distribución de puntos y horas

De acuerdo con los aportes realizados por cada uno de los integrantes del equipo y de común acuerdo, se distribuyeron cien puntos de la siguiente forma:

1. Ana María Hernández Lasso: 33 puntos
2. William Andrés Bayona Vergara: 33 puntos
3. Juan Sebastián Ardila López: 33 puntos

Las horas de trabajo:

1. Ana María Hernández Lasso: 8 horas
2. William Andrés Bayona Vergara: 8 horas
3. Juan Sebastián Ardila López: 5 horas

