# -*- coding: utf-8 -*-
"""
Generador de la Base de Conocimiento Institucional y Corpus de Consultas
de la Universidad Nacional del Altiplano - Puno (UNA Puno).

Cubre 3 perfiles (Aspirantes, Estudiantes, Docentes) y 7 categorías temáticas.
Produce:
  - data/base_conocimiento_una_puno.json  (42 documentos oficiales estructurados)
  - data/dataset_consultas_una_puno.csv   (corpus etiquetado para entrenamiento/validación/prueba)
  - data/consultas_evaluacion_rag.json    (conjunto externo con doc_ids esperados + fuera de dominio)
  - data/diccionario_categorias.json      (mapa id -> categoría y perfil)
"""

import csv
import json
import random
from pathlib import Path

SEED = 42
random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIAS = {
    0: {"nombre": "Admisión y Modalidades", "perfil": "Aspirante"},
    1: {"nombre": "CEPRE-UNA y Carreras", "perfil": "Aspirante"},
    2: {"nombre": "Matrícula y Gestión Académica", "perfil": "Estudiante"},
    3: {"nombre": "Trámites, Prácticas y Grados", "perfil": "Estudiante"},
    4: {"nombre": "Bienestar Universitario y Becas", "perfil": "Estudiante"},
    5: {"nombre": "Normativa y Gestión Docente", "perfil": "Docente"},
    6: {"nombre": "Investigación y Repositorio", "perfil": "Docente"},
}

# =============================================================================
# 1. BASE DE CONOCIMIENTO INSTITUCIONAL UNA PUNO (42 FRAGMENTOS ESTRUCTURADOS)
# =============================================================================
BASE_CONOCIMIENTO = [
    # --- 0: Admisión y Modalidades (Aspirante) ---
    {
        "doc_id": "ADM-01",
        "categoria_id": 0,
        "categoria": "Admisión y Modalidades",
        "perfil": "Aspirante",
        "titulo": "Requisitos de inscripción para el Examen General de Admisión UNA Puno",
        "contenido": (
            "Para postular al Examen General de Admisión de la Universidad Nacional del Altiplano Puno "
            "el aspirante debe presentar DNI vigente, certificado original de estudios secundarios completos "
            "(o constancia de logros de aprendizaje emitida por el MINEDU), fotografía digital reciente en fondo blanco "
            "y el comprobante de pago por derecho de inscripción según el TUPA vigente. La preinscripción se realiza "
            "en el portal oficial de la Dirección de Admisión (admision.unap.edu.pe) y la validación biométrica "
            "presencial en el campus universitario según el cronograma publicado."
        ),
        "fuente_oficial": "Reglamento General de Admisión – UNA Puno / Dirección de Admisión",
        "oficina_derivacion": "Dirección de Admisión (Ciudad Universitaria – Puno, admision.unap.edu.pe)",
    },
    {
        "doc_id": "ADM-02",
        "categoria_id": 0,
        "categoria": "Admisión y Modalidades",
        "perfil": "Aspirante",
        "titulo": "Modalidades de Examen Extraordinario de Admisión",
        "contenido": (
            "La UNA Puno contempla el ingreso por Examen Extraordinario en las siguientes modalidades: "
            "primeros puestos de educación secundaria (1.° y 2.° puesto), deportistas calificados acreditados por el IPD, "
            "personas con discapacidad (carné CONADIS), víctimas del terrorismo (PIR), traslado externo nacional o "
            "internacional, traslado interno y segunda profesión o graduados/titulados. Cada modalidad exige acreditar "
            "su condición con documentación oficial ante la Dirección de Admisión dentro de los plazos establecidos."
        ),
        "fuente_oficial": "Reglamento General de Admisión – Modalidades Extraordinarias UNA Puno",
        "oficina_derivacion": "Dirección de Admisión – Área de Modalidades Extraordinarias",
    },
    {
        "doc_id": "ADM-03",
        "categoria_id": 0,
        "categoria": "Admisión y Modalidades",
        "perfil": "Aspirante",
        "titulo": "Estructura del examen de admisión y áreas académicas",
        "contenido": (
            "El examen de admisión de la UNA Puno evalúa aptitud académica (razonamiento verbal y razonamiento matemático) "
            "y conocimientos distribuidos según tres áreas principales: Biomédicas, Ingenierías y Sociales. "
            "Cada escuela profesional asigna ponderaciones específicas a las materias del prospecto vigente "
            "(por ejemplo, mayor peso en matemática y física para Ingenierías). Las vacantes se cubren en estricto "
            "orden de mérito respetando el puntaje mínimo aprobado por Consejo Universitario."
        ),
        "fuente_oficial": "Prospecto de Admisión – Dirección de Admisión UNA Puno",
        "oficina_derivacion": "Dirección de Admisión UNA Puno",
    },
    {
        "doc_id": "ADM-04",
        "categoria_id": 0,
        "categoria": "Admisión y Modalidades",
        "perfil": "Aspirante",
        "titulo": "Publicación de resultados, vacantes y constancia de ingreso",
        "contenido": (
            "Los resultados oficiales del examen de admisión se publican el mismo día de la evaluación en el portal "
            "institucional de la Dirección de Admisión. Quienes alcanzan una vacante deben realizar el trámite de "
            "verificación de documentos originales y recabar su Constancia de Ingreso dentro del cronograma establecido; "
            "de no completar la acreditación en la fecha programada, la vacante queda sujeta a lo dispuesto en el reglamento."
        ),
        "fuente_oficial": "Reglamento General de Admisión – Acreditación de Ingresantes UNA Puno",
        "oficina_derivacion": "Dirección de Admisión – Mesa de Acreditación de Ingresantes",
    },
    {
        "doc_id": "ADM-05",
        "categoria_id": 0,
        "categoria": "Admisión y Modalidades",
        "perfil": "Aspirante",
        "titulo": "Traslado externo e interno hacia una escuela profesional",
        "contenido": (
            "Para solicitar traslado externo hacia la UNA Puno el postulante debe acreditar haber aprobado al menos "
            "cuatro periodos lectivos semestrales o dos anuales (o setenta y dos créditos) en la universidad de origen, "
            "presentando certificados de estudios originales, sílabos visados y constancia de no haber sido separado por "
            "medida disciplinaria. El traslado interno aplica para estudiantes regulares de la propia UNA Puno que cumplan "
            "con el mínimo de créditos aprobados y alcancen vacante en la evaluación extraordinaria."
        ),
        "fuente_oficial": "Ley Universitaria N.° 30220 / Reglamento de Admisión UNA Puno",
        "oficina_derivacion": "Dirección de Admisión / Dirección de Escuela Profesional destino",
    },
    {
        "doc_id": "ADM-06",
        "categoria_id": 0,
        "categoria": "Admisión y Modalidades",
        "perfil": "Aspirante",
        "titulo": "Normas del día del examen y objetos prohibidos",
        "contenido": (
            "El día del examen de admisión el postulante debe portar únicamente su DNI original, constancia de "
            "inscripción impresa, lápiz 2B, borrador y tajador dentro de los horarios de ingreso establecidos. "
            "Está estrictamente prohibido llevar teléfonos celulares, relojes inteligentes, audífonos, calculadoras, "
            "mochilas o cualquier dispositivo electrónico; su tenencia conlleva la anulación automática de la prueba "
            "y el retiro del postulante del recinto universitario."
        ),
        "fuente_oficial": "Directiva de Seguridad del Proceso de Admisión – UNA Puno",
        "oficina_derivacion": "Comisión Central de Admisión (CCA – UNA Puno)",
    },
    # --- 1: CEPRE-UNA y Carreras (Aspirante) ---
    {
        "doc_id": "CEP-01",
        "categoria_id": 1,
        "categoria": "CEPRE-UNA y Carreras",
        "perfil": "Aspirante",
        "titulo": "Ingreso directo mediante el Centro Preuniversitario (CEPRE-UNA)",
        "contenido": (
            "El Centro Preuniversitario de la UNA Puno (CEPRE-UNA) prepara a los aspirantes en ciclos regulares e "
            "intensivos y ofrece vacantes de ingreso directo en todas las escuelas profesionales. El ingreso directo "
            "se obtiene por estricto orden de mérito según el promedio ponderado de las evaluaciones parciales y "
            "simulacros oficiales rendidos durante el ciclo, cumpliendo el porcentaje mínimo de asistencia exigido."
        ),
        "fuente_oficial": "Reglamento del Centro Preuniversitario – CEPRE-UNA Puno",
        "oficina_derivacion": "Dirección del CEPRE-UNA (Puno / sedes autorizadas)",
    },
    {
        "doc_id": "CEP-02",
        "categoria_id": 1,
        "categoria": "CEPRE-UNA y Carreras",
        "perfil": "Aspirante",
        "titulo": "Inscripción, sedes y modalidades de estudio en CEPRE-UNA",
        "contenido": (
            "La inscripción al CEPRE-UNA se efectúa en línea mediante su plataforma oficial adjuntando copia de DNI, "
            "comprobante de pago en las entidades financieras autorizadas y datos del área académica elegida "
            "(Ingenierías, Biomédicas o Sociales). El CEPRE-UNA suele habilitar grupos en modalidad presencial "
            "(sede Puno y filiales regionales como Juliaca) y modalidad virtual según la programación de cada ciclo."
        ),
        "fuente_oficial": "Guía del Postulante CEPRE-UNA – UNA Puno",
        "oficina_derivacion": "Secretaría Académica del CEPRE-UNA",
    },
    {
        "doc_id": "CEP-03",
        "categoria_id": 1,
        "categoria": "CEPRE-UNA y Carreras",
        "perfil": "Aspirante",
        "titulo": "Oferta académica y facultades de la UNA Puno",
        "contenido": (
            "La Universidad Nacional del Altiplano Puno ofrece más de treinta escuelas profesionales organizadas "
            "en facultades de las áreas de Ingenierías (Sistemas, Civil, Minas, Estadística, Mecánica Eléctrica, "
            "Electrónica, Química, Agroindustrial, entre otras), Biomédicas (Medicina Humana, Enfermería, Odontología, "
            "Nutrición, Biología, Veterinaria) y Sociales (Derecho, Contabilidad, Administración, Economía, Educación, "
            "Sociología, Turismo, Comunicación, Trabajo Social). Todos los programas tienen licenciamiento institucional SUNEDU."
        ),
        "fuente_oficial": "Catálogo de Oferta Académica – Vicerrectorado Académico UNA Puno",
        "oficina_derivacion": "Oficina de Imagen Institucional / Vicerrectorado Académico",
    },
    {
        "doc_id": "CEP-04",
        "categoria_id": 1,
        "categoria": "CEPRE-UNA y Carreras",
        "perfil": "Aspirante",
        "titulo": "Escuela Profesional de Ingeniería de Sistemas (EPIS – FIMEES)",
        "contenido": (
            "La Escuela Profesional de Ingeniería de Sistemas pertenece a la Facultad de Ingeniería Mecánica Eléctrica, "
            "Electrónica y Sistemas (FIMEES). Tiene una duración de diez semestres académicos (5 años) y forma profesionales "
            "en ingeniería de software, inteligencia artificial, ciencia de datos, redes, seguridad informática y gestión "
            "de tecnologías de información. Otorga el grado académico de Bachiller en Ingeniería de Sistemas y el título "
            "profesional de Ingeniero de Sistemas."
        ),
        "fuente_oficial": "Currículo de Estudios vigente – EPIS / FIMEES UNA Puno",
        "oficina_derivacion": "Dirección de Escuela Profesional de Ingeniería de Sistemas (EPIS)",
    },
    {
        "doc_id": "CEP-05",
        "categoria_id": 1,
        "categoria": "CEPRE-UNA y Carreras",
        "perfil": "Aspirante",
        "titulo": "Diferencia entre postular por CEPRE-UNA y Examen General",
        "contenido": (
            "La diferencia principal radica en el mecanismo de evaluación: en el Examen General el postulante rinde "
            "una única prueba presencial de conocimientos y aptitud, mientras que en el CEPRE-UNA el estudiante recibe "
            "clases académicas durante el ciclo y compite por vacantes reservadas acumulando puntaje en exámenes "
            "parciales. Quien no logra vacante directa por CEPRE-UNA mantiene su derecho a inscribirse en el Examen General."
        ),
        "fuente_oficial": "Reglamento de Admisión y Reglamento CEPRE-UNA",
        "oficina_derivacion": "CEPRE-UNA / Dirección de Admisión",
    },
    {
        "doc_id": "CEP-06",
        "categoria_id": 1,
        "categoria": "CEPRE-UNA y Carreras",
        "perfil": "Aspirante",
        "titulo": "Requisitos de idioma extranjero y cómputo en las carreras",
        "contenido": (
            "Durante la formación de pregrado en la UNA Puno, conforme a la Ley Universitaria N.° 30220, el estudiante "
            "debe acreditar el dominio de un idioma extranjero (preferentemente inglés) o lengua nativa (quechua o aymara) "
            "a nivel básico o intermedio según el plan de estudios, además de competencias digitales. El Centro de Idiomas "
            "(CIUNA) y los centros de cómputo institucionales brindan formación y exámenes de suficiencia reconocidos."
        ),
        "fuente_oficial": "Reglamento Académico de Pregrado / Centro de Idiomas (CIUNA)",
        "oficina_derivacion": "Centro de Idiomas de la UNA Puno (CIUNA)",
    },
    # --- 2: Matrícula y Gestión Académica (Estudiante) ---
    {
        "doc_id": "MAT-01",
        "categoria_id": 2,
        "categoria": "Matrícula y Gestión Académica",
        "perfil": "Estudiante",
        "titulo": "Proceso de matrícula regular y matrícula extemporánea",
        "contenido": (
            "La matrícula de estudiantes regulares en la UNA Puno se realiza cada semestre a través del Sistema "
            "Integrado de Gestión Académica (SIGA / plataforma académica institucional) respetando el cronograma "
            "publicado por la Dirección de Gestión Académica. Requiere no tener deudas ni bloqueos administrativos "
            "y realizar el pago por concepto de matrícula (o gratuidad aplicable a estudiantes invictos según normativa). "
            "Quienes no se matriculen en el periodo regular pueden acceder a matrícula extemporánea con recargo."
        ),
        "fuente_oficial": "Reglamento Académico de Pregrado – UNA Puno",
        "oficina_derivacion": "Dirección de Gestión Académica (DGA) / Coordinación Académica de Escuela",
    },
    {
        "doc_id": "MAT-02",
        "categoria_id": 2,
        "categoria": "Matrícula y Gestión Académica",
        "perfil": "Estudiante",
        "titulo": "Límite de créditos por semestre y matrícula condicionada",
        "contenido": (
            "Un estudiante regular se matricula normalmente hasta en 22 créditos por semestre (y un mínimo de 12 créditos "
            "para mantener la condición de estudiante regular). Los alumnos con promedio ponderado sobresaliente pueden "
            "solicitar ampliación de créditos ante su Dirección de Escuela. Por el contrario, desaprobar una misma "
            "asignatura por tercera vez activa la matrícula condicionada conforme al artículo 102 de la Ley Universitaria, "
            "pudiendo cursar solo dicha materia o bajo las restricciones vigentes."
        ),
        "fuente_oficial": "Reglamento Académico de Pregrado / Ley Universitaria N.° 30220 Art. 102",
        "oficina_derivacion": "Dirección de Escuela Profesional / Coordinación Académica",
    },
    {
        "doc_id": "MAT-03",
        "categoria_id": 2,
        "categoria": "Matrícula y Gestión Académica",
        "perfil": "Estudiante",
        "titulo": "Sistema de evaluación, escala vigesimal y asistencia mínima",
        "contenido": (
            "La evaluación del aprendizaje en la UNA Puno emplea la escala vigesimal de 0 a 20 puntos, siendo once (11) "
            "la nota mínima aprobatoria; la fracción igual o mayor a 0.5 favorece al estudiante solo en el promedio final. "
            "La asistencia a clases teóricas y prácticas es obligatoria: superar el 30 % de inasistencias injustificadas "
            "inhabilita al estudiante en la asignatura (condición de inhabilitado por inasistencia)."
        ),
        "fuente_oficial": "Reglamento de Evaluación del Aprendizaje – UNA Puno",
        "oficina_derivacion": "Dirección de Escuela Profesional / Vicerrectorado Académico",
    },
    {
        "doc_id": "MAT-04",
        "categoria_id": 2,
        "categoria": "Matrícula y Gestión Académica",
        "perfil": "Estudiante",
        "titulo": "Reserva de matrícula y reincorporación de estudios",
        "contenido": (
            "El estudiante que por motivos de salud, trabajo o fuerza mayor no pueda continuar sus estudios puede "
            "solicitar Reserva de Matrícula mediante solicitud dirigida a su Dirección de Escuela o Decanato dentro "
            "del plazo fijado en el calendario académico. La reserva puede otorgarse hasta por un máximo de tres (3) "
            "años consecutivos o alternos. Para retornar, el alumno solicita reincorporación antes del inicio del semestre."
        ),
        "fuente_oficial": "Reglamento Académico de Pregrado – Reserva y Reincorporación UNA Puno",
        "oficina_derivacion": "Dirección de Escuela Profesional / Mesa de Partes de Facultad",
    },
    {
        "doc_id": "MAT-05",
        "categoria_id": 2,
        "categoria": "Matrícula y Gestión Académica",
        "perfil": "Estudiante",
        "titulo": "Retiro de cursos, rectificación de matrícula y cursos dirigidos",
        "contenido": (
            "Durante las primeras semanas del semestre se habilita el periodo de rectificación de matrícula para "
            "agregar o retirar asignaturas según disponibilidad de cupos y prerrequisitos. El retiro de curso fuera "
            "de plazo requiere justificación documentada aprobada por la escuela. Los cursos dirigidos o de nivelación "
            "(ciclo de verano) se autorizan excepcionalmente para estudiantes egresantes o casos previstos en el reglamento."
        ),
        "fuente_oficial": "Directiva de Matrícula y Rectificación – DGA UNA Puno",
        "oficina_derivacion": "Coordinación Académica de Escuela Profesional",
    },
    {
        "doc_id": "MAT-06",
        "categoria_id": 2,
        "categoria": "Matrícula y Gestión Académica",
        "perfil": "Estudiante",
        "titulo": "Convalidación de asignaturas y cambio de plan curricular",
        "contenido": (
            "La convalidación procede para estudiantes ingresantes por traslado externo, traslado interno, segunda "
            "profesión o adecuación por cambio de currículo. Se requiere presentar certificados de estudios oficiales "
            "y sílabos sellados de los cursos aprobados cuya similitud de contenidos sea al menos del 75 % respecto "
            "al plan vigente, siendo evaluados por la Comisión de Convalidaciones de la escuela profesional."
        ),
        "fuente_oficial": "Reglamento de Convalidación de Estudios – UNA Puno",
        "oficina_derivacion": "Comisión de Convalidaciones de la Escuela Profesional",
    },
    # --- 3: Trámites, Prácticas y Grados (Estudiante) ---
    {
        "doc_id": "TRA-01",
        "categoria_id": 3,
        "categoria": "Trámites, Prácticas y Grados",
        "perfil": "Estudiante",
        "titulo": "Prácticas Preprofesionales en la Escuela Profesional (EPIS / FIMEES)",
        "contenido": (
            "Las prácticas preprofesionales son requisito curricular obligatorio a partir de los ciclos superiores "
            "(generalmente desde el VII u VIII ciclo, con créditos mínimos aprobados). El estudiante solicita una "
            "Carta de Presentación ante la Dirección de Escuela, registra su plan de prácticas con un docente asesor "
            "y al culminar las horas reglamentarias presenta su Informe Final de Prácticas y constancia de la entidad "
            "receptora para su aprobación y calificación."
        ),
        "fuente_oficial": "Reglamento de Prácticas Preprofesionales – FIMEES / EPIS UNA Puno",
        "oficina_derivacion": "Comisión de Prácticas Preprofesionales de la Escuela (EPIS)",
    },
    {
        "doc_id": "TRA-02",
        "categoria_id": 3,
        "categoria": "Trámites, Prácticas y Grados",
        "perfil": "Estudiante",
        "titulo": "Requisitos para obtener el Grado Académico de Bachiller",
        "contenido": (
            "Para tramitar el Grado Académico de Bachiller en la UNA Puno se requiere haber aprobado la totalidad "
            "de créditos del plan curricular, contar con constancia de egresado, acreditar el conocimiento de idioma "
            "extranjero o lengua nativa (CIUNA), no registrar adeudos con biblioteca, laboratorios ni bienestar "
            "universitario, presentar constancia de prácticas preprofesionales, fotografías tamaño pasaporte, "
            "comprobante de pago TUPA y cumplir las disposiciones vigentes sobre trabajo de investigación o bachillerato."
        ),
        "fuente_oficial": "Reglamento de Grados y Títulos – UNA Puno / Ley N.° 31971",
        "oficina_derivacion": "Oficina de Grados y Títulos de Facultad / Secretaría General",
    },
    {
        "doc_id": "TRA-03",
        "categoria_id": 3,
        "categoria": "Trámites, Prácticas y Grados",
        "perfil": "Estudiante",
        "titulo": "Modalidades de Titulación Profesional (Tesis y Suficiencia Profesional)",
        "contenido": (
            "El Título Profesional en la UNA Puno exige contar previamente con el grado de Bachiller registrado en "
            "SUNEDU y aprobar una de las modalidades establecidas: (1) elaboración y sustentación pública de una Tesis "
            "(individual o en pares según normativa de facultad) o (2) Trabajo de Suficiencia Profesional para egresados "
            "que acrediten experiencia laboral calificada en su especialidad. Todo borrador pasa por control de similitud "
            "antiplagio (Turnitin) antes de dictaminarse la fecha de sustentación."
        ),
        "fuente_oficial": "Reglamento General de Grados y Títulos – UNA Puno",
        "oficina_derivacion": "Unidad de Investigación y Grados y Títulos de la Facultad",
    },
    {
        "doc_id": "TRA-04",
        "categoria_id": 3,
        "categoria": "Trámites, Prácticas y Grados",
        "perfil": "Estudiante",
        "titulo": "Constancias académicas, récord de notas y tercio/quinto superior",
        "contenido": (
            "Los estudiantes pueden solicitar constancia de estudios, constancia de matrícula, certificado oficial "
            "de estudios, récord académico y constancia de pertenecer al tercio o quinto superior. El trámite se inicia "
            "con el pago de la tasa del TUPA en el banco o caja autorizada y la presentación del Formulario Único de "
            "Trámite (FUT) por Mesa de Partes presencial o virtual de la facultad u Oficina de Registro Académico."
        ),
        "fuente_oficial": "TUPA vigente y Guía de Trámites Documentarios – UNA Puno",
        "oficina_derivacion": "Oficina de Registro y Archivo Académico / Mesa de Partes Virtual",
    },
    {
        "doc_id": "TRA-05",
        "categoria_id": 3,
        "categoria": "Trámites, Prácticas y Grados",
        "perfil": "Estudiante",
        "titulo": "Uso del Formulario Único de Trámite (FUT) y Mesa de Partes",
        "contenido": (
            "Toda petición administrativa o académica formal en la UNA Puno (reclamos de notas, constancias, reservas, "
            "cartas de presentación, expedientes de grados) se canaliza mediante el Formulario Único de Trámite (FUT), "
            "consignando nombres completos, código de estudiante, escuela profesional, sumilla clara y documentos "
            "adjuntos en PDF o físico. El expediente recibe un número de registro para su seguimiento."
        ),
        "fuente_oficial": "Manual de Procedimientos Administrativos (MAPRO) – Trámite Documentario UNA Puno",
        "oficina_derivacion": "Oficina de Trámite Documentario / Mesa de Partes de Facultad",
    },
    {
        "doc_id": "TRA-06",
        "categoria_id": 3,
        "categoria": "Trámites, Prácticas y Grados",
        "perfil": "Estudiante",
        "titulo": "Constancia de no adeudo (biblioteca, laboratorios y bienestar)",
        "contenido": (
            "Para gestionar el grado de bachiller, título profesional o traslado definitivo es obligatorio presentar "
            "la Constancia de No Adeudo, que certifica que el estudiante no tiene libros pendientes en la Biblioteca "
            "Central o especializada, equipos prestados en laboratorios ni obligaciones pendientes en la Oficina de "
            "Bienestar Universitario o caja institucional."
        ),
        "fuente_oficial": "Directiva de Expedientes de Grados y Títulos – Secretaría General UNA Puno",
        "oficina_derivacion": "Biblioteca Central / Laboratorios de Facultad / OBU",
    },
    # --- 4: Bienestar Universitario y Becas (Estudiante) ---
    {
        "doc_id": "BIE-01",
        "categoria_id": 4,
        "categoria": "Bienestar Universitario y Becas",
        "perfil": "Estudiante",
        "titulo": "Comedor Universitario: requisitos y evaluación socioeconómica",
        "contenido": (
            "El Comedor Universitario de la UNA Puno brinda alimentación subvencionada (desayuno, almuerzo y cena) "
            "a estudiantes regulares de escasos recursos económicos y buen rendimiento académico. Para acceder se "
            "debe postular en la convocatoria semestral de la Oficina de Bienestar Universitario (OBU), presentando "
            "ficha socioeconómica, clasificación SISFOH, constancia de matrícula y récord de notas para la evaluación "
            "por trabajadoras sociales."
        ),
        "fuente_oficial": "Reglamento del Comedor Universitario – Oficina de Bienestar Universitario (OBU)",
        "oficina_derivacion": "Oficina de Bienestar Universitario (OBU) – Servicio Social",
    },
    {
        "doc_id": "BIE-02",
        "categoria_id": 4,
        "categoria": "Bienestar Universitario y Becas",
        "perfil": "Estudiante",
        "titulo": "Residencia Universitaria (Vivienda Estudiantil)",
        "contenido": (
            "La Residencia Universitaria está dirigida a estudiantes regulares provenientes de provincias o zonas "
            "alejadas de la ciudad de Puno que demuestren situación de vulnerabilidad socioeconómica y rendimiento "
            "académico satisfactorio. La selección incluye evaluación documentaria, entrevista social y verificación "
            "de matrícula vigente. Los residentes deben cumplir las normas de convivencia del internado."
        ),
        "fuente_oficial": "Reglamento de Residencia Estudiantil – OBU UNA Puno",
        "oficina_derivacion": "Oficina de Bienestar Universitario (OBU) – Área de Vivienda",
    },
    {
        "doc_id": "BIE-03",
        "categoria_id": 4,
        "categoria": "Bienestar Universitario y Becas",
        "perfil": "Estudiante",
        "titulo": "Servicio médico, odontológico y atención psicológica (OBU)",
        "contenido": (
            "Todos los estudiantes matriculados en la UNA Puno tienen acceso gratuito a atención primaria en salud, "
            "medicina general, odontología, enfermería, tópico de emergencias y consejería psicológica en el Centro "
            "Médico Universitario de la OBU. Para la atención basta presentar el DNI o carné universitario vigente "
            "y solicitar cita en admisión del centro médico dentro del campus."
        ),
        "fuente_oficial": "Guía de Servicios de Salud Universitaria – OBU UNA Puno",
        "oficina_derivacion": "Centro Médico y Servicio Psicopedagógico – OBU UNA Puno",
    },
    {
        "doc_id": "BIE-04",
        "categoria_id": 4,
        "categoria": "Bienestar Universitario y Becas",
        "perfil": "Estudiante",
        "titulo": "Becas PRONABEC (Beca 18, Beca Permanencia) y apoyo institucional",
        "contenido": (
            "La UNA Puno es institución elegible para los programas de PRONABEC, entre ellos Beca 18 (para ingresantes) "
            "y Beca Permanencia (para estudiantes regulares de universidades públicas con alto rendimiento académico "
            "y condición de pobreza o pobreza extrema). La OBU y las direcciones de escuela emiten las constancias de "
            "matrícula y rendimiento requeridas para postular o renovar la beca cada semestre."
        ),
        "fuente_oficial": "Bases PRONABEC / Oficina de Bienestar Universitario UNA Puno",
        "oficina_derivacion": "OBU – Coordinación de Becas y Apoyo Socioeconómico",
    },
    {
        "doc_id": "BIE-05",
        "categoria_id": 4,
        "categoria": "Bienestar Universitario y Becas",
        "perfil": "Estudiante",
        "titulo": "Trámite y vigencia del Carné Universitario SUNEDU",
        "contenido": (
            "El Carné Universitario oficial es emitido por SUNEDU a través de la universidad y otorga el derecho al "
            "medio pasaje en transporte público y descuentos culturales. El estudiante matriculado realiza el pago "
            "por derecho de emisión en las fechas convocadas por la Dirección de Gestión Académica, verifica su foto "
            "en el sistema y recoge el carné en su escuela profesional o en la oficina designada."
        ),
        "fuente_oficial": "Directiva de Emisión del Carné Universitario – DGA / SUNEDU",
        "oficina_derivacion": "Dirección de Gestión Académica / Coordinación de Escuela",
    },
    {
        "doc_id": "BIE-06",
        "categoria_id": 4,
        "categoria": "Bienestar Universitario y Becas",
        "perfil": "Estudiante",
        "titulo": "Actividades deportivas, culturales y seguro universitario",
        "contenido": (
            "La Oficina de Bienestar Universitario promueve talleres deportivos (fútbol, vóley, básquet, atletismo, "
            "ajedrez) y elencos culturales (danzas altiplánicas, tuna universitaria, música y teatro). Los estudiantes "
            "que integran selecciones oficiales pueden gestionar permisos académicos por representación institucional "
            "y orientación sobre afiliación al SIS o cobertura de salud vigente."
        ),
        "fuente_oficial": "Reglamento de Deporte y Cultura – OBU UNA Puno",
        "oficina_derivacion": "OBU – Área de Deporte, Recreación y Cultura",
    },
    # --- 5: Normativa y Gestión Docente (Docente) ---
    {
        "doc_id": "DOC-01",
        "categoria_id": 5,
        "categoria": "Normativa y Gestión Docente",
        "perfil": "Docente",
        "titulo": "Distribución de carga académica lectiva y no lectiva docente",
        "contenido": (
            "Antes del inicio de cada semestre académico, los departamentos académicos aprueban la distribución de "
            "carga académica lectiva (dictado de clases teóricas y prácticas) y no lectiva (preparación de clases, "
            "investigación, tutoría, asesoría de tesis y gestión universitaria) según la categoría y dedicación del "
            "docente (Dedicación Exclusiva, Tiempo Completo o Tiempo Parcial), conforme al Estatuto Universitario."
        ),
        "fuente_oficial": "Estatuto Universitario y Reglamento de Carga Académica – UNA Puno",
        "oficina_derivacion": "Dirección de Departamento Académico / Vicerrectorado Académico (VRAC)",
    },
    {
        "doc_id": "DOC-02",
        "categoria_id": 5,
        "categoria": "Normativa y Gestión Docente",
        "perfil": "Docente",
        "titulo": "Elaboración, visación y publicación de sílabos por competencias",
        "contenido": (
            "Todo docente ordinario o contratado debe elaborar y subir el sílabo de sus asignaturas en el formato "
            "institucional por competencias al aula virtual y al sistema académico antes de la primera semana de clases. "
            "El sílabo incluye logros de aprendizaje, programación semanal por unidades, criterios de evaluación, "
            "rúbricas y referencias bibliográficas actualizadas, y es revisado por el Departamento Académico y la Escuela."
        ),
        "fuente_oficial": "Directiva de Planificación Curricular y Sílabos – VRAC UNA Puno",
        "oficina_derivacion": "Dirección de Departamento Académico / Dirección de Escuela Profesional",
    },
    {
        "doc_id": "DOC-03",
        "categoria_id": 5,
        "categoria": "Normativa y Gestión Docente",
        "perfil": "Docente",
        "titulo": "Registro de notas, cierre de actas y rectificación de calificaciones",
        "contenido": (
            "Los docentes registran las evaluaciones parciales y el promedio final en el Sistema Académico dentro "
            "de las fechas establecidas en el calendario universitario, imprimiendo y firmando las actas promocionales "
            "para su entrega a la Dirección de Escuela. Una vez cerradas las actas, cualquier rectificación por error "
            "material requiere solicitud fundamentada del docente y resolución aprobatoria del Decanato o Consejo de Facultad."
        ),
        "fuente_oficial": "Reglamento de Evaluación y Actas Académicas – DGA / VRAC UNA Puno",
        "oficina_derivacion": "Dirección de Escuela Profesional / Oficina de Registro Académico",
    },
    {
        "doc_id": "DOC-04",
        "categoria_id": 5,
        "categoria": "Normativa y Gestión Docente",
        "perfil": "Docente",
        "titulo": "Ratificación, promoción docente y año sabático",
        "contenido": (
            "Los docentes ordinarios (Auxiliar, Asociado y Principal) se someten periódicamente a procesos de "
            "ratificación y pueden postular a promoción docente evaluando grados académicos (maestría o doctorado), "
            "producción científica, desempeño lectivo y participación institucional, según la Ley Universitaria N.° 30220 "
            "y el reglamento interno. Los docentes principales y asociados con antigüedad reglamentaria pueden solicitar "
            "año sabático con fines de investigación o publicación."
        ),
        "fuente_oficial": "Reglamento de Ingreso, Ratificación y Promoción Docente – UNA Puno",
        "oficina_derivacion": "Vicerrectorado Académico / Unidad de Recursos Humanos – Escalafón Docente",
    },
    {
        "doc_id": "DOC-05",
        "categoria_id": 5,
        "categoria": "Normativa y Gestión Docente",
        "perfil": "Docente",
        "titulo": "Licencias, permisos, comisiones de servicio y capacitación docente",
        "contenido": (
            "Los docentes pueden gestionar licencias con o sin goce de haber (por salud, capacitación de posgrado, "
            "estudios doctorales o motivos particulares) y comisiones de servicio para congresos o eventos académicos. "
            "La solicitud se presenta con anticipación al Departamento Académico adjuntando el plan de recuperación "
            "de clases o propuesta de reemplazo para no perjudicar el avance silábico."
        ),
        "fuente_oficial": "Reglamento de Control de Asistencia y Licencias Docentes – UNA Puno",
        "oficina_derivacion": "Unidad de Recursos Humanos / Decanato de Facultad",
    },
    {
        "doc_id": "DOC-06",
        "categoria_id": 5,
        "categoria": "Normativa y Gestión Docente",
        "perfil": "Docente",
        "titulo": "Programa de Tutoría Universitaria y acompañamiento estudiantil",
        "contenido": (
            "La tutoría universitaria forma parte de la carga no lectiva del docente. Cada docente tutor recibe un "
            "grupo asignado de estudiantes para realizar seguimiento del rendimiento académico, identificar casos de "
            "riesgo de deserción o matrícula condicionada, orientar sobre hábitos de estudio y derivar casos "
            "socioemocionales al servicio psicopedagógico de la OBU, presentando su informe semestral de tutoría."
        ),
        "fuente_oficial": "Reglamento del Sistema de Tutoría Universitaria – VRAC UNA Puno",
        "oficina_derivacion": "Coordinación de Tutoría de Facultad / Dirección de Tutoría UNA Puno",
    },
    # --- 6: Investigación y Repositorio (Docente) ---
    {
        "doc_id": "INV-01",
        "categoria_id": 6,
        "categoria": "Investigación y Repositorio",
        "perfil": "Docente",
        "titulo": "Convocatorias de proyectos de investigación y fondos concursables (VRI)",
        "contenido": (
            "El Vicerrectorado de Investigación (VRI) convoca periódicamente concursos de proyectos de investigación "
            "científica, tecnológica y de innovación financiados con recursos ordinarios, canon minero o fondos "
            "especiales (FEDU). Los docentes ordinarios y contratados habilitados presentan su proyecto en la "
            "plataforma del VRI alineado a las líneas de investigación institucionales, indicando equipo investigador, "
            "cronograma, presupuesto y entregables (artículos indizados o prototipos)."
        ),
        "fuente_oficial": "Reglamento de Proyectos de Investigación – Vicerrectorado de Investigación (VRI)",
        "oficina_derivacion": "Vicerrectorado de Investigación (VRI) – Dirección de Gestión de la Investigación",
    },
    {
        "doc_id": "INV-02",
        "categoria_id": 6,
        "categoria": "Investigación y Repositorio",
        "perfil": "Docente",
        "titulo": "Semilleros de investigación e integración de estudiantes tesistas",
        "contenido": (
            "La UNA Puno promueve los semilleros y círculos de investigación dirigidos por un docente asesor con "
            "participación de estudiantes de pregrado. Los semilleros registrados ante la Unidad de Investigación "
            "de la facultad y el VRI pueden acceder a capacitación metodológica, apoyo para ponencias en congresos "
            "y financiamiento de pequeños proyectos formativos vinculados a tesis."
        ),
        "fuente_oficial": "Directiva de Semilleros de Investigación – VRI UNA Puno",
        "oficina_derivacion": "Unidad de Investigación de Facultad / Dirección de Innovación y Transferencia",
    },
    {
        "doc_id": "INV-03",
        "categoria_id": 6,
        "categoria": "Investigación y Repositorio",
        "perfil": "Docente",
        "titulo": "Publicación científica, revistas indizadas y registro RENACYT / CTI Vitae",
        "contenido": (
            "Los docentes investigadores deben mantener actualizado su perfil en CTI Vitae (CONCYTEC), ORCID y "
            "Google Scholar consignando correctamente la filiación institucional 'Universidad Nacional del Altiplano'. "
            "El VRI reconoce y promueve la publicación de artículos originales en revistas indizadas en Scopus, Web of "
            "Science y SciELO, así como en las revistas científicas editadas por la propia universidad, facilitando la "
            "calificación e incorporación al registro nacional RENACYT."
        ),
        "fuente_oficial": "Política de Filiación Institucional y Publicaciones – VRI UNA Puno",
        "oficina_derivacion": "VRI – Dirección de Producción Intelectual y Editorial Universitaria",
    },
    {
        "doc_id": "INV-04",
        "categoria_id": 6,
        "categoria": "Investigación y Repositorio",
        "perfil": "Docente",
        "titulo": "Depósito en el Repositorio Institucional y control antiplagio (Turnitin)",
        "contenido": (
            "Toda tesis de pregrado y posgrado, trabajo de investigación y producción científica financiada por la "
            "UNA Puno debe someterse a verificación de originalidad mediante software antiplagio institucional "
            "(Turnitin), respetando el porcentaje máximo de similitud permitido por el reglamento vigente. "
            "Tras la aprobación y sustentación, el documento final con hoja de autorización se deposita en el "
            "Repositorio Institucional Digital (repositorio.unap.edu.pe) articulado con ALICIA – CONCYTEC."
        ),
        "fuente_oficial": "Reglamento del Repositorio Institucional y Código de Ética en Investigación – VRI",
        "oficina_derivacion": "Dirección del Repositorio Institucional – VRI UNA Puno",
    },
    {
        "doc_id": "INV-05",
        "categoria_id": 6,
        "categoria": "Investigación y Repositorio",
        "perfil": "Docente",
        "titulo": "Designación de asesor y miembros de jurado de tesis (Plataforma PILAR)",
        "contenido": (
            "En la UNA Puno la gestión de proyectos y borradores de tesis se realiza mediante la plataforma institucional "
            "de investigación (PILAR / sistema del VRI). El docente designado como director/asesor de tesis orienta el "
            "diseño metodológico y valida la originalidad del trabajo, mientras que el jurado dictaminador evalúa el "
            "proyecto y el borrador dentro de los plazos reglamentarios para emitir su dictamen y participar en la sustentación."
        ),
        "fuente_oficial": "Reglamento de Investigación Formativa y Plataforma PILAR – VRI UNA Puno",
        "oficina_derivacion": "Coordinación de Investigación de Facultad / Soporte PILAR – VRI",
    },
    {
        "doc_id": "INV-06",
        "categoria_id": 6,
        "categoria": "Investigación y Repositorio",
        "perfil": "Docente",
        "titulo": "Comité de Ética en Investigación y propiedad intelectual",
        "contenido": (
            "Los proyectos de investigación que involucren seres humanos, encuestas con datos personales sensibles, "
            "muestras biológicas o animales deben contar con el aval del Comité Institucional de Ética en Investigación "
            "y el consentimiento informado correspondiente. Asimismo, los desarrollos de software, patentes y obras "
            "académicas se rigen por el Reglamento de Propiedad Intelectual de la UNA Puno y las normas de INDECOPI."
        ),
        "fuente_oficial": "Código de Ética en la Investigación y Reglamento de Propiedad Intelectual – VRI",
        "oficina_derivacion": "Comité de Ética en Investigación / Oficina de Transferencia Tecnológica – VRI",
    },
]

# =============================================================================
# 2. GENERADOR DE CORPUS REALISTA DE CONSULTAS (ESTILO PERUANO / PUNO)
# =============================================================================
# Combinamos 55-60 frases semilla redactadas a mano por categoría + variaciones
# naturales de contexto/registro (formal, coloquial estudiantil, consulta corta,
# consulta con referencia a la UNA Puno) asegurando 0 duplicados y diversidad real.

SEMILLAS = {
    0: [
        "¿Cuáles son los requisitos para inscribirme al examen general de admisión de la UNA Puno?",
        "¿Dónde se realiza la preinscripción para postular a la Universidad Nacional del Altiplano?",
        "¿Qué documentos debo presentar el día de la validación biométrica para el examen de admisión?",
        "¿Puedo postular por examen extraordinario si ocupé el primer puesto en mi colegio?",
        "¿Cómo funciona la modalidad de ingreso para deportistas calificados acreditados por el IPD?",
        "¿Qué requisitos piden para postular con carné CONADIS en la UNA Puno?",
        "¿Cómo solicito traslado externo desde otra universidad hacia la UNA Puno?",
        "¿Cuántos créditos aprobados necesito para hacer traslado externo a la UNA?",
        "¿Qué áreas evalúa el examen de admisión de la Universidad Nacional del Altiplano?",
        "¿Cuántas preguntas de razonamiento matemático y verbal vienen en el examen general?",
        "¿Dónde publican los resultados del examen de admisión de la UNA Puno?",
        "¿Qué trámites hago si ya ingresé y necesito sacar mi constancia de ingreso?",
        "¿Qué pasa si no recojo mi constancia de ingreso dentro del cronograma?",
        "¿Qué objetos están prohibidos llevar el día del examen de admisión?",
        "¿Me pueden anular el examen si llevo reloj inteligente o celular?",
        "¿Qué lápiz y materiales debo llevar el domingo del examen de admisión?",
        "¿Cómo funciona el ingreso por modalidad de segunda profesión o titulados?",
        "¿Los graduados de otra carrera dan examen general o examen extraordinario?",
        "¿Cuál es el puntaje mínimo para alcanzar una vacante en admisión?",
        "¿Cómo se hace el traslado interno a otra escuela profesional dentro de la UNA Puno?",
        "¿Aceptan constancia de logros de aprendizaje del MINEDU en lugar del certificado de estudios?",
        "¿Cuánto cuesta el derecho de inscripción para el examen de admisión y dónde se paga?",
        "¿Cuándo se publican las vacantes por escuela profesional para el próximo proceso de admisión?",
        "¿Puedo postular siendo víctima del terrorismo con acreditación del PIR?",
        "¿Dónde queda la Dirección de Admisión para consultar sobre mi inscripción?",
        "¿A qué hora abren las puertas del campus el día del examen general?",
        "¿Necesito DNI vigente o puedo dar el examen de admisión con DNI vencido?",
        "¿Qué materias tienen mayor peso para postular al área de Ingenierías?",
        "¿En qué página web se descarga el prospecto de admisión vigente?",
        "¿Cómo acredito mis documentos originales después de ganar una vacante?",
        "¿Cuántos semestres necesito haber cursado para pedir traslado externo?",
        "¿Puedo cambiar de carrera después de haberme preinscrito al examen?",
        "¿Qué pasa si llego tarde a la validación biométrica de admisión?",
        "¿El examen de admisión de Biomédicas tiene preguntas diferentes al de Sociales?",
        "¿Puedo llevar calculadora básica o mochila al campus el día del examen?",
        "¿Qué constancia de no haber sido separado piden para el traslado externo?",
        "¿Cómo me inscribo al examen extraordinario de primeros puestos de secundaria?",
        "¿Existe examen de admisión dos veces al año en la UNA Puno?",
        "¿Si ocupé el segundo puesto en quinto de secundaria puedo ingresar por extraordinario?",
        "¿Dónde verifico mi aula y pabellón asignado para rendir el examen de admisión?",
        "quiero postular a la una puno que papeles necesito llevar",
        "cuales son las modalidades del examen extraordinario en la una",
        "donde veo si ingrese al examen general de admision",
        "me piden certificado de estudios original para postular o sirve el digital del minedu",
        "como es el traslado interno para cambiarme a ingenieria de sistemas",
        "puedo llevar mochila o celular el dia del examen de admision",
        "como saco mi constancia de ingreso despues de salir en la lista de ingresantes",
        "que cursos entran en el examen de admision para el area de ingenierias",
        "si tengo titulo universitario como postulo por segunda profesion",
        "que pasa si no presento mis documentos originales tras ingresar por admision",
    ],
    1: [
        "¿Cómo funciona el ingreso directo a través del CEPRE-UNA?",
        "¿Cuáles son los requisitos para inscribirme en el ciclo regular del CEPRE-UNA?",
        "¿El CEPRE-UNA ofrece modalidad virtual además de presencial en Puno?",
        "¿Hay filial del CEPRE-UNA en Juliaca para prepararme?",
        "¿Cuántos exámenes parciales se rinden para lograr vacante directa en el CEPRE-UNA?",
        "¿Si no alcanzo vacante en el CEPRE-UNA puedo postular igual al examen general?",
        "¿Qué carreras profesionales ofrece la Universidad Nacional del Altiplano Puno?",
        "¿Cuántos semestres dura la carrera de Ingeniería de Sistemas en la UNA Puno?",
        "¿A qué facultad pertenece la Escuela Profesional de Ingeniería de Sistemas?",
        "¿Qué áreas de especialización tiene Ingeniería de Sistemas en FIMEES?",
        "¿Cuál es la diferencia entre prepararse en el CEPRE-UNA y dar examen general?",
        "¿La UNA Puno cuenta con licenciamiento institucional de SUNEDU?",
        "¿Qué carreras pertenecen al área de Ingenierías en la UNA Puno?",
        "¿La universidad tiene Medicina Humana, Enfermería y Odontología?",
        "¿Qué escuelas profesionales hay en el área de Ciencias Sociales en la UNA?",
        "¿Se requiere acreditar idioma inglés o quechua durante la carrera?",
        "¿Dónde puedo estudiar inglés o dar examen de suficiencia en la UNA Puno?",
        "¿Qué ofrece el Centro de Idiomas CIUNA para los futuros estudiantes?",
        "¿Qué grado y título profesional otorga la carrera de Ingeniería de Sistemas?",
        "¿En qué consiste el ciclo intensivo del Centro Preuniversitario CEPRE-UNA?",
        "¿Exigen asistencia mínima en las clases del CEPRE-UNA para acceder a ingreso directo?",
        "¿Cómo se calcula el promedio ponderado en el CEPRE-UNA?",
        "¿Qué carreras ofrece la Facultad de Ingeniería Mecánica Eléctrica, Electrónica y Sistemas?",
        "¿Dónde puedo revisar la malla curricular y el perfil profesional de EPIS?",
        "¿Puedo inscribirme al CEPRE-UNA si todavía estoy terminando el quinto de secundaria?",
        "¿Qué áreas académicas tiene el CEPRE-UNA al momento de inscribirme?",
        "¿El CEPRE-UNA reserva vacantes para todas las escuelas profesionales?",
        "¿Cómo realizo el pago de matrícula para el ciclo del CEPRE-UNA?",
        "¿Qué idiomas nativos acepta el CIUNA como requisito curricular?",
        "¿Cuántas carreras en total dicta la UNA Puno actualmente?",
        "¿Qué campo laboral tiene un egresado de Ingeniería de Sistemas de la UNA Puno?",
        "¿Es obligatorio llevar cursos de cómputo o competencias digitales en la carrera?",
        "¿Dónde está ubicada la oficina o secretaría académica del CEPRE-UNA?",
        "¿El CEPRE-UNA realiza simulacros oficiales antes de los exámenes parciales?",
        "¿Conviene más entrar por CEPRE-UNA o por examen general?",
        "¿La UNA Puno tiene carrera de Derecho, Contabilidad y Administración?",
        "¿Qué facultades abarcan las carreras de Biomédicas en la UNA Puno?",
        "¿Puedo elegir sede Juliaca al momento de inscribirme en el CEPRE-UNA?",
        "¿Cuándo inician las inscripciones del próximo ciclo del centro preuniversitario?",
        "¿Qué requisitos piden para el examen de suficiencia en el CIUNA?",
        "como entro por ingreso directo del cepre una",
        "cuantos años dura ingenieria de sistemas en la una puno",
        "el cepre una tiene clases virtuales o solo presenciales",
        "que carreras de ingenieria hay en la universidad nacional del altiplano",
        "cual es la diferencia entre el cepre y el examen general de la una",
        "donde queda el centro de idiomas ciuna y si sirve quechua o aymara",
        "que facultad es fimees y que escuelas tiene",
        "puedo inscribirme al cepre una en la sede de juliaca",
        "que cursos lleva un estudiante de sistemas en la una puno",
        "si no agarro vacante en cepre igual doy examen general",
    ],
    2: [
        "¿Cómo realizo mi matrícula regular en el sistema académico SIGA de la UNA Puno?",
        "¿Qué pasa si se me pasó la fecha de matrícula regular y necesito matrícula extemporánea?",
        "¿Cuál es el número máximo de créditos que puedo matricular en un semestre?",
        "¿Cuántos créditos mínimos debo llevar para ser considerado estudiante regular?",
        "¿Puedo solicitar ampliación de créditos si tengo buen promedio ponderado?",
        "¿Qué significa caer en matrícula condicionada por desaprobar un curso tres veces?",
        "¿Cuál es la nota mínima aprobatoria en la escala vigesimal de la UNA Puno?",
        "¿El medio punto a favor aplica en exámenes parciales o solo en el promedio final?",
        "¿Con qué porcentaje de inasistencias quedo inhabilitado en una asignatura?",
        "¿Cómo tramito una reserva de matrícula si no podré estudiar este semestre?",
        "¿Por cuántos años como máximo puedo solicitar reserva de matrícula?",
        "¿Qué pasos debo seguir para mi reincorporación académica tras una reserva?",
        "¿Cuándo se habilita el periodo de rectificación de matrícula para agregar o retirar cursos?",
        "¿Cómo solicito el retiro de un curso después del plazo de rectificación?",
        "¿Quiénes pueden llevar cursos dirigidos o cursos de nivelación en ciclo de verano?",
        "¿Cómo solicito la convalidación de cursos por cambio de plan curricular?",
        "¿Qué porcentaje de similitud en sílabos piden para convalidar una asignatura?",
        "¿Qué documentos debo presentar ante la Comisión de Convalidaciones?",
        "¿Los estudiantes invictos tienen gratuidad en la matrícula semestral?",
        "¿Por qué me aparece bloqueo administrativo en el sistema al intentar matricularme?",
        "¿Dónde consulto el cronograma oficial de matrículas de la Dirección de Gestión Académica?",
        "¿Qué ocurre si jalo por tercera vez un curso obligatorio según la Ley Universitaria?",
        "¿Cómo justifico mis inasistencias por salud para no quedar inhabilitado?",
        "¿Puedo matricularme en un curso si todavía no aprobé su prerrequisito?",
        "¿Cómo hago para cambiar de grupo o turno durante la rectificación de matrícula?",
        "¿Dónde solicito la autorización para llevar más de 22 créditos?",
        "¿Cuál es la escala de calificación oficial en pregrado de la UNA Puno?",
        "¿Si tengo 10.5 en el promedio final apruebo la asignatura?",
        "¿Cuánto recargo tiene la matrícula extemporánea y dónde se gestiona?",
        "¿Ante qué oficina presento mi solicitud de reincorporación antes del inicio de clases?",
        "¿Se pueden convalidar cursos aprobados en otra universidad tras un traslado externo?",
        "¿Cuántos cursos puedo llevar si estoy con matrícula condicionada?",
        "¿Hasta qué semana del ciclo puedo retirar una asignatura sin perjudicar mi récord?",
        "¿Qué requisitos piden para abrir un curso dirigido si soy egresante?",
        "¿El promedio ponderado influye para pedir ampliación de créditos?",
        "¿Qué oficina atiende problemas técnicos con la matrícula en el SIGA?",
        "¿Las inasistencias en prácticas de laboratorio también cuentan para el 30 %?",
        "¿Puedo hacer reserva de matrícula de forma consecutiva o alterna?",
        "¿Qué necesito para adecuarme a un nuevo plan de estudios en mi escuela?",
        "¿Dónde verifico mis prerrequisitos y avance curricular antes de matricularme?",
        "me olvide matricularme en fecha regular como hago matricula extemporanea",
        "con cuanto de nota se aprueba un curso en la una puno",
        "si falte mas del 30 por ciento me inhabilitan del curso",
        "cuantos creditos maximos puedo jalar o llevar en un semestre",
        "como pido reserva de matricula por motivos de trabajo",
        "que pasa si jalo tres veces la misma materia en la una",
        "como retiro un curso en la rectificacion de matricula",
        "quiero convalidar cursos que lleve en mi anterior plan curricular",
        "como solicito reincorporacion despues de haber reservado matricula",
        "si tengo 10.5 de promedio final redondea a 11 o jalo",
    ],
    3: [
        "¿Desde qué ciclo puedo iniciar mis prácticas preprofesionales en EPIS?",
        "¿Cómo solicito una carta de presentación para realizar mis prácticas preprofesionales?",
        "¿Qué documentos debo entregar al finalizar mis prácticas preprofesionales?",
        "¿Cuáles son los requisitos completos para tramitar el grado académico de Bachiller?",
        "¿Necesito constancia de idioma extranjero del CIUNA para sacar mi bachiller?",
        "¿Qué modalidades existen para obtener el título profesional en la UNA Puno?",
        "¿Puedo titularme por trabajo de suficiencia profesional si tengo experiencia laboral?",
        "¿La tesis para titularme puede hacerse en pares o solo de manera individual?",
        "¿Cómo tramito una constancia de estudios o constancia de matrícula?",
        "¿Dónde solicito mi constancia de pertenecer al tercio o quinto superior?",
        "¿Cómo saco mi certificado oficial de estudios y récord académico?",
        "¿Qué es el Formulario Único de Trámite (FUT) y qué datos debe llevar?",
        "¿Cómo presento un expediente por Mesa de Partes virtual de mi facultad?",
        "¿Dónde obtengo la constancia de no adeudo de biblioteca, laboratorios y bienestar?",
        "¿Es obligatorio tener el grado de bachiller registrado en SUNEDU antes de titularme?",
        "¿Qué requisitos pide la oficina de Grados y Títulos de FIMEES para el expediente de bachiller?",
        "¿Dónde verifico las tasas vigentes del TUPA para constancias y títulos?",
        "¿Necesito un docente asesor para aprobar mi plan de prácticas preprofesionales?",
        "¿Cómo tramito mi constancia de egresado al terminar el décimo semestre?",
        "¿La tesis de titulación debe pasar obligatoriamente por Turnitin antes de sustentar?",
        "¿Qué oficinas firman la constancia de no adeudo para graduación?",
        "¿Cómo hago seguimiento al número de expediente ingresado por Mesa de Partes?",
        "¿Puedo solicitar un reclamo formal de notas usando el FUT?",
        "¿Dónde recojo mi diploma de bachiller o título profesional después de la colación?",
        "¿Qué tamaño de fotografías piden para el trámite de grado de bachiller?",
        "¿Cuál es el procedimiento para validar mi informe final de prácticas en EPIS?",
        "¿Cómo acredito mi experiencia laboral para la modalidad de suficiencia profesional?",
        "¿Dónde pago los derechos del TUPA para obtener mi certificado de estudios?",
        "¿La constancia de no adeudo también es exigida para traslado definitivo?",
        "¿Cuántas horas de prácticas preprofesionales exige el reglamento de la escuela?",
        "¿Qué trámites administrativos se gestionan ante la Oficina de Registro y Archivo Académico?",
        "¿Cómo presento mi solicitud de sustentación pública de tesis en la facultad?",
        "¿El bachillerato requiere no tener deudas en caja ni en la OBU?",
        "¿Puedo tramitar la constancia de quinto superior de manera virtual?",
        "¿Qué sumilla debo poner en el FUT para pedir carta de presentación de prácticas?",
        "¿Cómo sé si mi título profesional ya fue remitido para registro en SUNEDU?",
        "¿Qué vigencia tiene la constancia de no adeudo para armar mi carpeta de bachiller?",
        "¿Quién aprueba la calificación final de las prácticas preprofesionales?",
        "¿Cuáles son los requisitos para obtener el certificado de estudios completos?",
        "¿Dónde descargo el formato oficial del FUT de la UNA Puno?",
        "como saco mi constancia de tercio superior en la una puno",
        "que papeles piden para tramitar el grado de bachiller",
        "donde pido carta de presentacion para mis practicas preprofesionales en epis",
        "como se llena y donde se presenta el fut en mesa de partes",
        "como saco mi constancia de no adeudo de biblioteca y laboratorios",
        "cuales son las modalidades para titularme despues del bachiller",
        "necesito certificado de ingles del ciuna para sacar el bachiller",
        "como tramito mi record academico y constancia de egresado",
        "puedo titularme por suficiencia profesional en ingenieria de sistemas",
        "donde pago el tupa para certificado de estudios",
    ],
    4: [
        "¿Cuáles son los requisitos para postular al comedor universitario de la UNA Puno?",
        "¿Cuándo se realiza la evaluación socioeconómica para el comedor universitario?",
        "¿Necesito tener clasificación SISFOH para acceder al comedor o residencia?",
        "¿Qué comidas incluye el servicio del comedor universitario?",
        "¿Quiénes pueden postular a la residencia universitaria de la UNA Puno?",
        "¿Qué documentos piden las trabajadoras sociales para la vivienda estudiantil?",
        "¿Los estudiantes de provincias tienen prioridad para la residencia estudiantil?",
        "¿Cómo accedo a atención médica gratuita en el Centro Médico Universitario?",
        "¿La UNA Puno ofrece atención odontológica y consejería psicológica para alumnos?",
        "¿Qué debo presentar para sacar cita en el centro médico de la OBU?",
        "¿La universidad participa en las convocatorias de Beca Permanencia de PRONABEC?",
        "¿Cómo tramito las constancias de matrícula y rendimiento para renovar Beca 18?",
        "¿Qué requisitos académicos pide Beca Permanencia para estudiantes de la UNA Puno?",
        "¿Cómo solicito el carné universitario oficial emitido por SUNEDU?",
        "¿Para qué sirve el carné universitario y cuánto dura su vigencia?",
        "¿Dónde recojo mi carné universitario una vez hecho el pago?",
        "¿Qué talleres deportivos y elencos culturales organiza Bienestar Universitario?",
        "¿Cómo me inscribo en la selección de fútbol, vóley o danzas de la UNA Puno?",
        "¿Los deportistas que representan a la universidad pueden pedir permiso académico?",
        "¿Dónde queda la Oficina de Bienestar Universitario (OBU) dentro del campus?",
        "¿Qué pasa si un residente incumple las normas de convivencia de la residencia?",
        "¿Debo renovar mi evaluación del comedor universitario cada semestre?",
        "¿El servicio psicopedagógico de la OBU tiene algún costo para estudiantes regulares?",
        "¿Cómo solicito apoyo socioeconómico si tengo dificultades económicas graves?",
        "¿Puedo atenderme en el tópico de emergencias de la OBU solo con mi DNI?",
        "¿La OBU orienta sobre la afiliación al SIS para universitarios?",
        "¿Qué requisitos piden para la convocatoria semestral del comedor universitario?",
        "¿Dónde subo mi foto para el trámite del carné universitario?",
        "¿Si soy estudiante regular con bajo promedio puedo perder el beneficio del comedor?",
        "¿Qué documentación valida la entrevista social para acceder a residencia estudiantil?",
        "¿La UNA Puno cuenta con tuna universitaria, teatro o grupos de música?",
        "¿Quién emite la constancia de alto rendimiento para postular a Beca Permanencia?",
        "¿Cuánto cuesta tramitar el carné universitario y cuándo salen las fechas?",
        "¿Los becarios de Beca 18 reciben orientación en la OBU?",
        "¿El comedor universitario atiende desayuno, almuerzo y cena?",
        "¿Qué requisitos debo cumplir para mantener mi vacante en la residencia universitaria?",
        "¿Dónde solicito una evaluación psicológica o consejería estudiantil en la UNA?",
        "¿Cómo accedo al beneficio del medio pasaje con el carné universitario?",
        "¿Qué áreas conforman la Oficina de Bienestar Universitario?",
        "¿Puedo postular al comedor si soy cachimbo recién matriculado?",
        "como postulo al comedor universitario de la una puno",
        "requisitos para entrar a la residencia universitaria de puno",
        "como saco cita en psicologia o medicina de la obu",
        "donde tramito y recojo mi carne universitario de sunedu",
        "como pido constancias para postular a beca permanencia de pronabec",
        "me piden sisfoh para el comedor universitario",
        "como me inscribo a talleres de deporte o danzas en bienestar",
        "el centro medico universitario es gratis para estudiantes matriculados",
        "que oficinas ven el apoyo socioeconomico y becas en la una",
        "puedo atenderme en odontologia de la obu solo llevando mi dni",
    ],
    5: [
        "¿Cómo se aprueba la distribución de carga académica lectiva y no lectiva docente?",
        "¿Cuál es la diferencia entre dedicación exclusiva, tiempo completo y tiempo parcial en la carga docente?",
        "¿Qué actividades forman parte de la carga no lectiva de un docente universitario?",
        "¿Hasta cuándo debo subir el sílabo por competencias al aula virtual y al sistema?",
        "¿Qué secciones obligatorias debe contener el sílabo institucional de la UNA Puno?",
        "¿Quién revisa y visa los sílabos elaborados por los docentes cada semestre?",
        "¿Cuál es el procedimiento para registrar las notas parciales y cerrar las actas promocionales?",
        "¿Cómo solicito una rectificación de notas si ya cerré el acta promocional por error material?",
        "¿Qué autoridad aprueba la rectificación de actas académicas cerradas?",
        "¿Cuáles son los criterios para el proceso de ratificación de docentes ordinarios?",
        "¿Qué requisitos se evalúan para la promoción docente de Auxiliar a Asociado o Principal?",
        "¿Cómo pueden solicitar el año sabático los docentes ordinarios de la UNA Puno?",
        "¿Qué docentes tienen derecho a pedir año sabático para investigación o publicación?",
        "¿Cómo gestiono una licencia con goce de haber por salud o estudios de doctorado?",
        "¿Qué trámite debo seguir para solicitar una licencia sin goce de haber?",
        "¿Cómo solicito comisión de servicio para participar en un congreso académico?",
        "¿Debo presentar un plan de recuperación de clases al pedir permiso o licencia docente?",
        "¿En qué consiste el Programa de Tutoría Universitaria asignado a los docentes?",
        "¿Cómo debo reportar los casos de riesgo académico detectados en mi grupo de tutoría?",
        "¿A qué oficina derivo a un estudiante tutorado que requiere apoyo psicopedagógico?",
        "¿Dónde presento mi informe semestral de actividades de tutoría universitaria?",
        "¿Qué dependencia aprueba los horarios y distribución de cursos de los docentes?",
        "¿Las actas de evaluación deben entregarse firmadas a la Dirección de Escuela?",
        "¿El grado de maestro o doctor es requisito para la promoción docente según la Ley 30220?",
        "¿Cómo justifico una inasistencia docente ante la Unidad de Recursos Humanos?",
        "¿Qué organismo lleva el escalafón docente y control de asistencia en la UNA Puno?",
        "¿El diseño de rúbricas de evaluación es obligatorio en el sílabo por competencias?",
        "¿Un docente contratado también debe registrar su sílabo antes de la primera semana?",
        "¿Cómo se solicita la ampliación de plazo para subir notas al sistema académico?",
        "¿Qué responsabilidades tiene un docente tutor respecto a alumnos con matrícula condicionada?",
        "¿Dónde se gestionan las licencias por capacitación de posgrado para docentes?",
        "¿Cuántas horas de carga lectiva corresponden según la dedicación docente?",
        "¿La asesoría de tesis y la tutoría se contabilizan dentro de la carga no lectiva?",
        "¿Qué formato debo presentar ante el Departamento Académico para mi comisión de servicio?",
        "¿Cómo funciona el procedimiento de evaluación del desempeño docente?",
        "¿Ante quién se eleva la solicitud de rectificación de nota tras el cierre del semestre?",
        "¿Qué documento respalda la designación de cursos de un docente cada ciclo?",
        "¿Cuál es el rol del Vicerrectorado Académico en la planificación de sílabos?",
        "¿Cómo se programa el reemplazo docente durante una licencia prolongada?",
        "¿Qué normativa rige el ingreso, ratificación y promoción en la carrera docente?",
        "soy docente como pido rectificacion de acta si ya cerre las notas",
        "hasta que fecha debo subir mis silabos por competencias al sistema",
        "como tramito licencia con goce de haber para estudios de posgrado",
        "donde presento mi informe semestral de tutoria universitaria",
        "que requisitos piden para promocion docente a categoria asociado",
        "como solicito comision de servicio para viajar a un congreso",
        "que actividades cuentan en la carga no lectiva docente",
        "como se solicita el año sabatico en la una puno",
        "quien aprueba la distribucion de carga academica del departamento",
        "como derivo a un estudiante de mi tutoria al servicio psicologico",
    ],
    6: [
        "¿Cómo postulo un proyecto de investigación a las convocatorias del Vicerrectorado de Investigación?",
        "¿Qué fondos concursables como FEDU o canon minero financian investigaciones en la UNA Puno?",
        "¿Qué requisitos debe incluir un proyecto presentado ante la plataforma del VRI?",
        "¿Cómo registro un semillero o círculo de investigación con estudiantes de pregrado?",
        "¿Qué beneficios o apoyo reciben los semilleros de investigación registrados en el VRI?",
        "¿Cómo debo consignar la filiación institucional de la UNA Puno en artículos científicos?",
        "¿Qué revistas indizadas reconoce el VRI para la calificación en RENACYT?",
        "¿Debo mantener actualizado mi perfil en CTI Vitae, ORCID y Google Scholar?",
        "¿Cuál es el procedimiento para pasar un borrador de tesis por el software antiplagio Turnitin?",
        "¿Cómo se deposita una tesis o artículo en el Repositorio Institucional de la UNA Puno?",
        "¿El Repositorio Institucional de la UNA Puno está articulado con ALICIA de CONCYTEC?",
        "¿Qué documentos se requieren para autorizar el depósito digital en repositorio.unap.edu.pe?",
        "¿Cómo funciona la plataforma PILAR para la gestión de proyectos y borradores de tesis?",
        "¿Qué funciones cumple el docente asesor y el jurado dictaminador en PILAR?",
        "¿Qué plazo tiene el jurado dictaminador para evaluar un proyecto o borrador de tesis?",
        "¿Cuándo debo solicitar el aval del Comité Institucional de Ética en Investigación?",
        "¿Los estudios con encuestas de datos personales sensibles requieren consentimiento informado?",
        "¿Cómo se protegen patentes, software y propiedad intelectual desarrollados en la UNA Puno?",
        "¿Qué oficina brinda orientación sobre registro de propiedad intelectual ante INDECOPI?",
        "¿Pueden los docentes contratados participar en proyectos de investigación concursables?",
        "¿Qué entregables exigen los proyectos financiados por el VRI (artículos Scopus o prototipos)?",
        "¿Cómo publico un artículo original en las revistas científicas editadas por la UNA Puno?",
        "¿Qué requisitos exige CONCYTEC para la incorporación al registro nacional RENACYT?",
        "¿Dónde solicito el reporte oficial de originalidad Turnitin antes de la sustentación?",
        "¿Cómo se conforma un equipo investigador con docentes y estudiantes tesistas?",
        "¿Qué oficina del VRI gestiona las convocatorias y seguimiento presupuestal de proyectos?",
        "¿Es obligatorio alinear mi proyecto a las líneas de investigación institucionales?",
        "¿Qué pasa si una tesis supera el porcentaje máximo de similitud en Turnitin?",
        "¿Cómo se asigna el jurado evaluador de tesis a través de la plataforma PILAR?",
        "¿Qué normativa regula la ética en la investigación y el uso de muestras biológicas?",
        "¿Los semilleros de investigación pueden solicitar apoyo para ponencias en congresos?",
        "¿Dónde encuentro las líneas de investigación vigentes de la facultad y del VRI?",
        "¿Cómo vinculo mi producción científica en Scopus o SciELO con mi perfil CTI Vitae?",
        "¿Quién emite la constancia de depósito en el Repositorio Institucional Digital?",
        "¿Qué criterios evalúa el Comité de Ética para aprobar un proyecto con seres humanos?",
        "¿Cuál es el papel de la Dirección de Producción Intelectual y Editorial Universitaria?",
        "¿Cómo registro un desarrollo de software universitario bajo el reglamento de propiedad intelectual?",
        "¿Cómo accedo a soporte técnico de la plataforma PILAR para dictaminar un borrador?",
        "¿Se puede financiar proyectos de investigación formativa mediante fondos del VRI?",
        "¿Qué debe verificar el director de tesis antes de dar conformidad al borrador en PILAR?",
        "como postulo a fondos de investigacion del vri o fedu",
        "como registro un semillero de investigacion con alumnos de sistemas",
        "como subo una tesis al repositorio institucional de la una puno",
        "donde paso el turnitin y cual es el control antiplagio del vri",
        "como dictamino un proyecto de tesis en la plataforma pilar",
        "cuando necesito aprobacion del comite de etica en investigacion",
        "como pongo la filiacion de la una puno para publicar en scopus",
        "requisitos para calificar a renacyt con cti vitae y orcid",
        "como registro propiedad intelectual o patente de software en el vri",
        "que oficina del vri ve los proyectos con canon minero",
    ],
}

# Prefijos y sufijos naturales para expandir variedad manteniendo naturalidad
PREFIJOS = [
    "",
    "Buenas tardes, ",
    "Disculpe, ",
    "Por favor, ",
    "Hola, quisiera saber ",
    "Consulta rápida: ",
    "En la UNA Puno, ",
    "Para el presente semestre, ",
    "Necesito información: ",
    "¿Me podría indicar ",
]

SUFIJOS = [
    "",
    " en la UNA Puno",
    " actualmente",
    " este año",
    ", por favor",
    " (EPIS / FIMEES)",
]


def limpiar_frase(texto: str) -> str:
    texto = " ".join(texto.split()).strip()
    return texto


def expandir_consultas():
    """
    Construye un corpus limpio, sin duplicados y balanceado (~150 consultas por clase = 1050 filas),
    separando primero las 50 semillas originales y generando variantes lingüísticas realistas.
    """
    filas = []
    vistos = set()

    for cat_id, lista in SEMILLAS.items():
        perfil = CATEGORIAS[cat_id]["perfil"]
        cat_nombre = CATEGORIAS[cat_id]["nombre"]
        generadas_cat = []

        # 1) Todas las semillas originales (50 por clase), conservando semilla_id
        # para evitar data leakage al particionar (StratifiedGroupKFold / split por grupo)
        for idx_s, s in enumerate(lista):
            s_clean = limpiar_frase(s)
            clave = s_clean.lower()
            semilla_id = f"C{cat_id}_S{idx_s:02d}"
            if clave not in vistos:
                vistos.add(clave)
                generadas_cat.append((s_clean, cat_id, cat_nombre, perfil, semilla_id))

        # 2) Variantes conversacionales controladas hasta llegar a 150 por clase
        intentos = 0
        while len(generadas_cat) < 150 and intentos < 2500:
            intentos += 1
            idx_s = random.randrange(len(lista))
            base = lista[idx_s]
            semilla_id = f"C{cat_id}_S{idx_s:02d}"
            pref = random.choice(PREFIJOS[1:])
            suf = random.choice(SUFIJOS)

            cuerpo = base.strip()
            sin_signos = cuerpo.lstrip("¿").rstrip("?").strip()
            if sin_signos:
                sin_signos_min = sin_signos[0].lower() + sin_signos[1:]
            else:
                continue

            if pref.startswith("¿"):
                candidata = f"{pref}{sin_signos_min}{suf}?"
            elif pref.startswith("Hola"):
                candidata = f"{pref}{sin_signos_min}{suf}."
            else:
                if cuerpo.startswith("¿"):
                    candidata = f"{pref}¿{sin_signos}{suf}?"
                else:
                    candidata = f"{pref}{sin_signos_min}{suf}"

            candidata = limpiar_frase(candidata)
            if candidata.lower().count("una puno") > 1 or candidata.lower().count("por favor") > 1:
                continue
            clave = candidata.lower()
            if clave not in vistos:
                vistos.add(clave)
                generadas_cat.append((candidata, cat_id, cat_nombre, perfil, semilla_id))

        filas.extend(generadas_cat)

    random.shuffle(filas)
    return filas


# =============================================================================
# 3. CONJUNTO EXTERNO DE EVALUACIÓN (CONSULTAS INÉDITAS + FUERA DE DOMINIO)
# =============================================================================
# 28 consultas en dominio (4 por categoría, redactadas de cero y NO presentes en
# SEMILLAS) con su doc_id esperado para evaluar Recall@1, Recall@3 y MRR,
# más 7 consultas fuera de dominio para evaluar el umbral anti-alucinación.
CONSULTAS_EVALUACION_RAG = [
    # Admisión (0)
    {"consulta": "Quiero postular en el próximo examen general, ¿qué papeles obligatorios debo llevar para inscribirme?", "categoria_id": 0, "doc_id_esperado": "ADM-01", "en_dominio": True},
    {"consulta": "Terminé primero en mi promoción del colegio, ¿puedo ingresar sin examen general?", "categoria_id": 0, "doc_id_esperado": "ADM-02", "en_dominio": True},
    {"consulta": "Estudio en otra universidad y ya aprobé dos años, ¿cómo me paso a la UNA Puno?", "categoria_id": 0, "doc_id_esperado": "ADM-05", "en_dominio": True},
    {"consulta": "¿Qué sucede si un postulante entra al examen con audífonos o teléfono móvil?", "categoria_id": 0, "doc_id_esperado": "ADM-06", "en_dominio": True},
    # CEPRE-UNA y Carreras (1)
    {"consulta": "¿Cómo se logra el ingreso directo estudiando en el centro preuniversitario de la UNA?", "categoria_id": 1, "doc_id_esperado": "CEP-01", "en_dominio": True},
    {"consulta": "¿Puedo prepararme en el CEPRE-UNA desde Juliaca o por internet?", "categoria_id": 1, "doc_id_esperado": "CEP-02", "en_dominio": True},
    {"consulta": "¿Cuánto dura Ingeniería de Sistemas y qué áreas tecnológicas enseña en la UNA Puno?", "categoria_id": 1, "doc_id_esperado": "CEP-04", "en_dominio": True},
    {"consulta": "¿Puedo acreditar quechua o inglés en el CIUNA para cumplir el requisito de idioma?", "categoria_id": 1, "doc_id_esperado": "CEP-06", "en_dominio": True},
    # Matrícula y Gestión Académica (2)
    {"consulta": "Me pasé de la fecha regular del SIGA, ¿todavía puedo hacer matrícula extemporánea?", "categoria_id": 2, "doc_id_esperado": "MAT-01", "en_dominio": True},
    {"consulta": "Si ya reprobé una materia dos veces y la vuelvo a jalar una tercera vez, ¿qué me pasa?", "categoria_id": 2, "doc_id_esperado": "MAT-02", "en_dominio": True},
    {"consulta": "¿Con cuántas faltas me inhabilitan y cuál es la nota mínima para aprobar?", "categoria_id": 2, "doc_id_esperado": "MAT-03", "en_dominio": True},
    {"consulta": "Por motivos de salud no estudiaré este ciclo, ¿cómo tramito mi reserva de matrícula?", "categoria_id": 2, "doc_id_esperado": "MAT-04", "en_dominio": True},
    # Trámites, Prácticas y Grados (3)
    {"consulta": "Estoy en octavo ciclo de Sistemas y necesito la carta de presentación para mis prácticas", "categoria_id": 3, "doc_id_esperado": "TRA-01", "en_dominio": True},
    {"consulta": "Ya acabé todos mis créditos, ¿qué requisitos debo juntar para tramitar el grado de bachiller?", "categoria_id": 3, "doc_id_esperado": "TRA-02", "en_dominio": True},
    {"consulta": "¿Además de la tesis existe otra modalidad para sacar mi título profesional?", "categoria_id": 3, "doc_id_esperado": "TRA-03", "en_dominio": True},
    {"consulta": "Necesito mi récord académico y una constancia de tercio superior, ¿cómo la solicito?", "categoria_id": 3, "doc_id_esperado": "TRA-04", "en_dominio": True},
    # Bienestar Universitario y Becas (4)
    {"consulta": "¿Cómo postulo al comedor universitario y qué pide la asistente social?", "categoria_id": 4, "doc_id_esperado": "BIE-01", "en_dominio": True},
    {"consulta": "Vengo de provincia y necesito vivienda estudiantil, ¿cómo aplico a la residencia?", "categoria_id": 4, "doc_id_esperado": "BIE-02", "en_dominio": True},
    {"consulta": "¿Hay psicólogo o dentista gratuito para alumnos dentro de la universidad?", "categoria_id": 4, "doc_id_esperado": "BIE-03", "en_dominio": True},
    {"consulta": "¿Dónde se gestiona el carné universitario de SUNEDU para pagar medio pasaje?", "categoria_id": 4, "doc_id_esperado": "BIE-05", "en_dominio": True},
    # Normativa y Gestión Docente (5)
    {"consulta": "¿Cómo se asignan las horas lectivas y no lectivas de un profesor a tiempo completo?", "categoria_id": 5, "doc_id_esperado": "DOC-01", "en_dominio": True},
    {"consulta": "¿Qué elementos obligatorios debe tener el sílabo por competencias antes de empezar clases?", "categoria_id": 5, "doc_id_esperado": "DOC-02", "en_dominio": True},
    {"consulta": "Me equivoqué al digitar una nota y el acta ya cerró, ¿cómo pido rectificación?", "categoria_id": 5, "doc_id_esperado": "DOC-03", "en_dominio": True},
    {"consulta": "Soy docente ordinario y deseo pedir licencia para asistir a un congreso internacional", "categoria_id": 5, "doc_id_esperado": "DOC-05", "en_dominio": True},
    # Investigación y Repositorio (6)
    {"consulta": "¿Cómo participo en los concursos de proyectos de investigación financiados con canon o FEDU?", "categoria_id": 6, "doc_id_esperado": "INV-01", "en_dominio": True},
    {"consulta": "¿Cómo debo colocar la afiliación de la UNA Puno en un paper para Scopus y RENACYT?", "categoria_id": 6, "doc_id_esperado": "INV-03", "en_dominio": True},
    {"consulta": "¿Cómo se verifica la similitud en Turnitin y se sube la tesis al repositorio digital?", "categoria_id": 6, "doc_id_esperado": "INV-04", "en_dominio": True},
    {"consulta": "Mi estudio recogerá datos personales de personas, ¿debo pasar por el Comité de Ética?", "categoria_id": 6, "doc_id_esperado": "INV-06", "en_dominio": True},
    # Fuera de dominio (7 consultas para probar el umbral anti-alucinación)
    {"consulta": "¿Cuál es la receta tradicional para preparar ceviche peruano en casa?", "categoria_id": -1, "doc_id_esperado": None, "en_dominio": False},
    {"consulta": "¿A qué hora juega el Real Madrid contra el Barcelona por la Champions League?", "categoria_id": -1, "doc_id_esperado": None, "en_dominio": False},
    {"consulta": "¿Cuánto cuesta un pasaje en bus cama de Puno a Arequipa mañana?", "categoria_id": -1, "doc_id_esperado": None, "en_dominio": False},
    {"consulta": "¿Cómo cambio la contraseña de mi cuenta de Netflix desde el televisor?", "categoria_id": -1, "doc_id_esperado": None, "en_dominio": False},
    {"consulta": "¿Qué clima hará en París durante el mes de julio?", "categoria_id": -1, "doc_id_esperado": None, "en_dominio": False},
    {"consulta": "¿Cuál es el precio del dólar hoy en las casas de cambio de Lima?", "categoria_id": -1, "doc_id_esperado": None, "en_dominio": False},
    {"consulta": "Recomiéndame una película de ciencia ficción para ver este fin de semana", "categoria_id": -1, "doc_id_esperado": None, "en_dominio": False},
]


def main():
    # Guardar diccionario de categorías
    with open(DATA_DIR / "diccionario_categorias.json", "w", encoding="utf-8") as f:
        json.dump(CATEGORIAS, f, ensure_ascii=False, indent=2)

    # Guardar base de conocimiento
    with open(DATA_DIR / "base_conocimiento_una_puno.json", "w", encoding="utf-8") as f:
        json.dump(BASE_CONOCIMIENTO, f, ensure_ascii=False, indent=2)

    # Generar y guardar dataset de consultas
    filas = expandir_consultas()
    csv_path = DATA_DIR / "dataset_consultas_una_puno.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["consulta", "label", "categoria", "perfil", "semilla_id"])
        for row in filas:
            writer.writerow(row)

    # Guardar conjunto de evaluación externa / RAG
    with open(DATA_DIR / "consultas_evaluacion_rag.json", "w", encoding="utf-8") as f:
        json.dump(CONSULTAS_EVALUACION_RAG, f, ensure_ascii=False, indent=2)

    print(f"Base de conocimiento: {len(BASE_CONOCIMIENTO)} documentos")
    print(f"Dataset de consultas: {len(filas)} filas ({len(filas)//len(CATEGORIAS)} por categoría aprox.)")
    print(f"Evaluación externa RAG: {len(CONSULTAS_EVALUACION_RAG)} consultas (28 en dominio + 7 fuera de dominio)")


if __name__ == "__main__":
    main()
