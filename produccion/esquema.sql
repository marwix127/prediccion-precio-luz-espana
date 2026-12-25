-- Tablas del sistema de predicción diaria. Pegar en Supabase > SQL Editor y ejecutar.
-- Se puede ejecutar varias veces sin perder datos.

-- Histórico horario con el que se entrena (privado)
create table if not exists public.datos_horarios (
    hora_utc        timestamptz primary key,
    precio          double precision,
    demanda_prev    double precision,
    eolica_prev     double precision,
    solar_prev      double precision,
    temp_media      double precision,
    viento_medio    double precision,
    radiacion_media double precision,
    -- cuándo se guardaron las previsiones usadas para predecir;
    -- nulo = previsión recuperada a posteriori (última versión publicada)
    previsiones_emitidas_en timestamptz
);

-- Gas: producto diario GDAES_D+1 de MIBGAS, por fecha de negociación (privado)
create table if not exists public.gas_diario (
    fecha_negociacion date primary key,
    precio            double precision not null
);

-- Predicciones emitidas (lectura pública, para la web). Nunca se modifican.
create table if not exists public.predicciones (
    hora_utc    timestamptz not null,
    modelo      text not null check (modelo in ('referencia', 'ridge', 'xgboost', 'media')),
    prediccion  double precision not null,
    emitida_en  timestamptz not null,
    valida      boolean not null,   -- emitida antes de las 12:00 del día anterior
    precio_real double precision,   -- se rellena cuando se publica
    primary key (hora_utc, modelo)
);

-- Error por día y modelo. Solo cuentan las predicciones emitidas a tiempo.
create or replace view public.mae_diario with (security_invoker = true) as
select (hora_utc at time zone 'Europe/Madrid')::date as fecha,
       modelo,
       avg(abs(prediccion - precio_real)) as mae,
       avg(prediccion - precio_real)      as sesgo,
       count(*)                           as horas
from public.predicciones
where valida and precio_real is not null
group by 1, 2;

-- Resumen acumulado en vivo por modelo
create or replace view public.resumen_modelos with (security_invoker = true) as
select modelo,
       avg(abs(prediccion - precio_real))              as mae,
       sqrt(avg(power(prediccion - precio_real, 2)))   as rmse,
       avg(prediccion - precio_real)                   as sesgo,
       count(distinct (hora_utc at time zone 'Europe/Madrid')::date) as dias
from public.predicciones
where valida and precio_real is not null
group by modelo;

-- ----------------------------------------------------------------------------
-- Predicción a dos días (prediccion_dos_dias.py, cada tarde)

-- Previsiones tal como se conocían dos días antes (privado).
-- Las de REE solo existen desde que funciona la tarea: no se pueden recuperar.
create table if not exists public.previsiones_dos_dias (
    hora_utc        timestamptz primary key,
    temp_media      double precision,
    viento_medio    double precision,
    radiacion_media double precision,
    demanda_prev    double precision,
    eolica_prev     double precision,
    solar_prev      double precision,
    emitidas_en     timestamptz    -- nulo = recuperada del archivo de Open-Meteo
);

-- 'sin_ree' es la que se publica. 'con_ree' usa además las previsiones de REE y se
-- guarda para compararlas en vivo.
create table if not exists public.predicciones_dos_dias (
    hora_utc    timestamptz not null,
    modelo      text not null check (modelo in ('referencia', 'sin_ree', 'con_ree')),
    prediccion  double precision not null,
    emitida_en  timestamptz not null,
    precio_real double precision,
    primary key (hora_utc, modelo)
);

create or replace view public.resumen_dos_dias with (security_invoker = true) as
select modelo,
       avg(abs(prediccion - precio_real))              as mae,
       sqrt(avg(power(prediccion - precio_real, 2)))   as rmse,
       avg(prediccion - precio_real)                   as sesgo,
       count(distinct (hora_utc at time zone 'Europe/Madrid')::date) as dias
from public.predicciones_dos_dias
where precio_real is not null
group by modelo;

-- Seguridad: la clave pública de la web solo puede LEER las predicciones
alter table public.datos_horarios enable row level security;
alter table public.gas_diario     enable row level security;
alter table public.predicciones   enable row level security;

drop policy if exists "lectura publica" on public.predicciones;
create policy "lectura publica" on public.predicciones
    for select to anon, authenticated using (true);

revoke all on public.datos_horarios, public.gas_diario, public.predicciones,
              public.mae_diario, public.resumen_modelos from anon, authenticated;
grant select on public.predicciones, public.mae_diario, public.resumen_modelos
    to anon, authenticated;

alter table public.previsiones_dos_dias  enable row level security;
alter table public.predicciones_dos_dias enable row level security;

drop policy if exists "lectura publica" on public.predicciones_dos_dias;
create policy "lectura publica" on public.predicciones_dos_dias
    for select to anon, authenticated using (true);

revoke all on public.previsiones_dos_dias, public.predicciones_dos_dias,
              public.resumen_dos_dias from anon, authenticated;
grant select on public.predicciones_dos_dias, public.resumen_dos_dias
    to anon, authenticated;
