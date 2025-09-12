En este proyecto se llevó a cabo analítica predictiva con el fin de intentar clasificar opiniones de la ciudadanía con los Objetivos de Desarrollo Sostenible (ODS). A contiunación se documentan las distintas etapas que se llevaron en el proceso.

# Documentación del proceso de aprendizaje automático

Para esta etapa, se desarrolló un canvas model que buscaba mostar los objetivos y alcances del proyecto analítico. El canvas model desarrollado es el siguiente:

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

Con esto podemos concluir que los datos cuentan con gran calidad y no es necesario completar valores faltantes o eliminar registros. Una vez se validó la calidad de los datos, es necesario empezar a procesar los textos de los ciudadanos. Para esto, se llevaron a cabo los siguientes pasos:


1. **Tokenización:** dividimos las frases o las oraciones en tokens (palabras)

2. **Lematización:** llevamos cada palabra o token a su base gramatical (comimos -> comer)

3. **Normalización:** aplicamos la función que reduce ruido en los tokens para poder unificar el texto



# Modelado y evaluación
# Resultados
## Descripción de los resultados obtenidos
## Análisis de palabras identificadas
## Resultados datos de prueba
## Video análisis
# Trabajo en equipo
## Roles de trabajo
## Tiempo trabajado
## Uso de IA 
## Distribución de puntos