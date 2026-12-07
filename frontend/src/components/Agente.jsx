import { useState } from "react";
import { preguntarAgente } from "../api.js";
import { EJEMPLOS } from "../ejemplos.js";

// Un botón por cada prueba del informe: así la demo se reproduce con un clic.
const PRUEBAS = [
  { nombre: "1 · Noticia", texto: EJEMPLOS.find((e) => e.nombre === "Falsa 2021").texto },
  { nombre: "2 · Pregunta general", texto: "Me llegó una noticia por WhatsApp, ¿cómo sé si un titular es sensacionalista?" },
  { nombre: "3 · Incompleta", texto: "¿Es falsa esto? El agua del grifo da cáncer" },
  { nombre: "4 · Fuera de alcance", texto: "Recomiéndame una receta de salteñas" },
];

const RUTAS = {
  verificar_noticia: "Verificar noticia",
  pregunta_general: "Pregunta general",
  incompleta: "Incompleta",
  fuera_de_alcance: "Fuera de alcance",
};

const pct = (p) => `${(p * 100).toFixed(1)} %`;

function Traza({ traza }) {
  return (
    <details className="traza">
      <summary>Traza: ruta, herramientas y guía</summary>
      <div className="paso"><h3>Router (LLM)</h3><p>{RUTAS[traza.ruta] ?? "—"} · {traza.motivo ?? "sin decisión"}</p></div>
      <div className="paso">
        <h3>Herramienta clasificar_noticia (/predict)</h3>
        {traza.herramientas.length === 0 && <p>No se usó.</p>}
        {traza.herramientas.map((h, i) => (
          <p key={i}>
            {h.resultado
              ? `${h.resultado.clase} · ${pct(h.resultado.probabilidad)} · ${h.resultado.modelo}`
              : `Error ${h.error}: ${h.mensaje}`}
            {traza.no_concluyente && " · no concluyente"}
          </p>
        ))}
      </div>
      {traza.consulta && (
        <div className="paso">
          <h3>Cadena: consulta (LLM) → guía → redacción (LLM)</h3>
          <p>Consulta: «{traza.consulta}»</p>
          <p>
            Secciones: {traza.secciones.length
              ? traza.secciones.map((s) => `${s.titulo} (${s.similitud})`).join(" · ")
              : "ninguna supera la similitud mínima"}
          </p>
        </div>
      )}
      {traza.errores.length > 0 && (
        <div className="paso"><h3>Errores</h3><p>{traza.errores.map((e) => e.codigo).join(", ")}</p></div>
      )}
      <div className="paso"><h3>Límites</h3><p>{traza.llamadas_llm} llamadas al LLM · {traza.duracion_s} s</p></div>
    </details>
  );
}

export default function Agente() {
  const [mensaje, setMensaje] = useState("");
  const [historial, setHistorial] = useState([]);
  const [error, setError] = useState("");
  const [cargando, setCargando] = useState(false);

  async function enviar() {
    setCargando(true);
    setError("");
    try {
      const r = await preguntarAgente(mensaje);
      setHistorial((h) => [{ pregunta: mensaje, ...r }, ...h]);
      setMensaje("");
    } catch (e) {
      setError(e.message);
    } finally {
      setCargando(false);
    }
  }

  return (
    <>
      <section className="tarjeta">
        <h2>Asistente de verificación</h2>
        <p className="ayuda">Pega una noticia completa para estimar si es falsa y saber qué revisar, o pregunta cómo verificar una noticia.</p>
        <div className="fila" style={{ marginTop: 0, marginBottom: 8 }}>
          {PRUEBAS.map((p) => (
            <button key={p.nombre} className="ejemplo" onClick={() => setMensaje(p.texto)}>{p.nombre}</button>
          ))}
        </div>
        <textarea
          aria-label="Mensaje para el asistente"
          value={mensaje}
          onChange={(e) => setMensaje(e.target.value)}
          placeholder="Escribe tu pregunta o pega la noticia…"
          style={{ minHeight: 120 }}
        />
        <div className="fila">
          <span className="contador">Cada mensaje se responde por separado.</span>
          <button className="primario" onClick={enviar} disabled={!mensaje.trim() || cargando}>
            {cargando ? "Pensando…" : "Enviar"}
          </button>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
      </section>
      {historial.map((h, i) => (
        <section key={historial.length - i} className="tarjeta">
          <p className="pregunta">{h.pregunta.length > 300 ? `${h.pregunta.slice(0, 300)}…` : h.pregunta}</p>
          {h.ruta && <span className="etiqueta ruta">{RUTAS[h.ruta]}</span>}
          <p className={`respuesta ${h.traza.errores.length ? "error" : ""}`}>{h.respuesta}</p>
          <Traza traza={h.traza} />
        </section>
      ))}
    </>
  );
}
