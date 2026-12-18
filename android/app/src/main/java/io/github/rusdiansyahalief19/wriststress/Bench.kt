package io.github.rusdiansyahalief19.wriststress

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

enum class Kind { CLASSIC, PAPAGEI }

data class ModelSpec(val file: String, val title: String, val kind: Kind, val bundled: Boolean)

val MODELS = listOf(
    ModelSpec(Assets.CLASSIC_LR, "F3 + logistic regression", Kind.CLASSIC, bundled = true),
    ModelSpec(Assets.CLASSIC_SVM, "F3 + SVM", Kind.CLASSIC, bundled = true),
    ModelSpec(Assets.PAPAGEI_F32, "PaPaGei-S encoder, float32", Kind.PAPAGEI, bundled = false),
    ModelSpec(Assets.PAPAGEI_INT8, "PaPaGei-S encoder, int8", Kind.PAPAGEI, bundled = false),
)

/** One thread, full graph optimisation: the settings used for the x86 numbers in the paper. */
fun sessionOptions(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
    setIntraOpNumThreads(1)
    setInterOpNumThreads(1)
    setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
}

fun modelBytes(ctx: Context, spec: ModelSpec): ByteArray? =
    if (spec.bundled) Assets.bytes(ctx, spec.file)
    else modelFile(ctx, spec.file).takeIf { it.isFile }?.readBytes()

/** Throws if the file is not the expected PaPaGei-S window encoder. */
fun validatePapagei(bytes: ByteArray) {
    val env = OrtEnvironment.getEnvironment()
    env.createSession(bytes, sessionOptions()).use { s ->
        val input = s.inputInfo["segments"]?.info as? TensorInfo ?: error("no input named 'segments'")
        check(input.shape.contentEquals(longArrayOf(6, 1, 1250))) { "input shape is ${input.shape.toList()}" }
        check(s.outputNames.contains("embedding")) { "no output named 'embedding'" }
    }
}

class Benchmark(
    private val ctx: Context,
    private val warmup: Int = 10,
    private val runs: Int = 100,
    private val progress: (String) -> Unit,
) {
    private val env = OrtEnvironment.getEnvironment()
    private val classic by lazy { ClassicData(ctx) }
    private val papagei by lazy { PapageiData(ctx) }

    fun run(): JSONObject {
        val out = JSONObject()
        out.put("app", "wrist-stress-benchmark ${BuildConfig.VERSION_NAME}")
        out.put("started_utc", utcNow())
        out.put("device", deviceInfo())
        out.put("settings", JSONObject().apply {
            put("onnxruntime", BuildConfig.ORT_VERSION)
            put("intra_op_threads", 1)
            put("graph_optimisation", "ALL_OPT")
            put("batch_size", 1)
            put("warmup_runs", warmup)
            put("timed_runs", runs)
            put("latency", "wall time of session.run for one 60 s window, inputs prepared beforehand")
            put("memory", "Debug.getPss before loading and the maximum after loading and every 10 runs")
        })
        out.put("thermal_status_start", thermalStatus())
        val results = JSONArray()
        for (spec in MODELS) {
            val bytes = modelBytes(ctx, spec)
            if (bytes == null) {
                results.put(JSONObject().put("file", spec.file).put("title", spec.title).put("skipped", "file not loaded"))
                continue
            }
            progress("${spec.title}: loading")
            results.put(runModel(spec, bytes))
        }
        out.put("models", results)
        out.put("thermal_status_end", thermalStatus())
        out.put("process_peak_rss_kb", procStatus("VmHWM"))
        out.put("finished_utc", utcNow())
        return out
    }

    private fun runModel(spec: ModelSpec, bytes: ByteArray): JSONObject {
        settle()
        val pssBefore = Debug.getPss()
        val t0 = System.nanoTime()
        val session = env.createSession(bytes, sessionOptions())
        val loadMs = (System.nanoTime() - t0) / 1e6
        val pssLoaded = Debug.getPss()
        var pssPeak = pssLoaded
        val name = session.inputNames.first()
        val inputs: List<OnnxTensor> = when (spec.kind) {
            Kind.CLASSIC -> (0 until 100).map { tensor(classic.window(it), longArrayOf(1, classic.nFeatures.toLong())) }
            Kind.PAPAGEI -> (0 until papagei.nWindows).map {
                tensor(papagei.window(it), longArrayOf(Assets.SEGMENTS_PER_WINDOW.toLong(), 1, Assets.SEGMENT_LENGTH.toLong()))
            }
        }
        val res = JSONObject().put("file", spec.file).put("title", spec.title).put("bytes", bytes.size)
        try {
            repeat(warmup) { i -> session.run(mapOf(name to inputs[i % inputs.size])).close() }
            val times = DoubleArray(runs)
            for (i in 0 until runs) {
                val t = System.nanoTime()
                session.run(mapOf(name to inputs[i % inputs.size])).close()
                times[i] = (System.nanoTime() - t) / 1e6
                if (i % 10 == 9) {
                    pssPeak = max(pssPeak, Debug.getPss())
                    progress("${spec.title}: ${i + 1} of $runs runs")
                }
            }
            times.sort()
            res.put("load_ms", round(loadMs))
            res.put("latency_ms_median", round(percentile(times, 0.5)))
            res.put("latency_ms_p90", round(percentile(times, 0.9)))
            res.put("latency_ms_min", round(times.first()))
            res.put("latency_ms_mean", round(times.average()))
            res.put("pss_kb_before_load", pssBefore)
            res.put("pss_kb_after_load", pssLoaded)
            res.put("pss_kb_peak", pssPeak)
            res.put("pss_kb_increase", pssPeak - pssBefore)
            progress("${spec.title}: checking outputs")
            res.put("check", if (spec.kind == Kind.CLASSIC) checkClassic(session, spec.file) else checkPapagei(session, spec.file))
        } finally {
            inputs.forEach { it.close() }
            session.close()
        }
        return res
    }

    /** All 1,603 windows in one batch, compared with the labels ONNX Runtime gave on x86. */
    private fun checkClassic(session: OrtSession, file: String): JSONObject {
        val x = tensor(classic.features, longArrayOf(classic.nWindows.toLong(), classic.nFeatures.toLong()))
        val (labels, probs) = x.use {
            session.run(mapOf(session.inputNames.first() to it)).use { r ->
                @Suppress("UNCHECKED_CAST")
                Pair(r.get(0).value as LongArray, r.get(1).value as Array<FloatArray>)
            }
        }
        val refLabels = classic.referenceLabels(file)
        val refProbs = classic.referenceProbabilities(file)
        var changed = 0
        var maxDiff = 0.0
        for (i in labels.indices) {
            if (labels[i].toInt() != refLabels[i]) changed++
            maxDiff = max(maxDiff, abs(probs[i][1] - refProbs[i]).toDouble())
        }
        return JSONObject()
            .put("windows", labels.size)
            .put("windows_changed_vs_x86", changed)
            .put("max_abs_diff_p_stress_vs_x86", maxDiff)
    }

    /** 30 windows; cosine similarity of the phone's embedding to the x86 float32 (and int8) embedding. */
    private fun checkPapagei(session: OrtSession, file: String): JSONObject {
        val name = session.inputNames.first()
        val toF32 = DoubleArray(papagei.nWindows)
        val toInt8 = DoubleArray(papagei.nWindows)
        for (i in 0 until papagei.nWindows) {
            val emb = tensor(papagei.window(i), longArrayOf(6, 1, 1250)).use { t ->
                session.run(mapOf(name to t)).use { r -> r.get(0).value as FloatArray }
            }
            toF32[i] = cosine(emb, papagei.referenceEmbedding(0, i))
            toInt8[i] = cosine(emb, papagei.referenceEmbedding(1, i))
        }
        val o = JSONObject()
            .put("windows", papagei.nWindows)
            .put("cosine_to_x86_float32_min", round(toF32.min(), 7))
            .put("cosine_to_x86_float32_mean", round(toF32.average(), 7))
        if (file == Assets.PAPAGEI_INT8) {
            o.put("cosine_to_x86_int8_min", round(toInt8.min(), 7))
            o.put("cosine_to_x86_int8_mean", round(toInt8.average(), 7))
        }
        return o
    }

    private fun tensor(data: FloatArray, shape: LongArray): OnnxTensor =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)

    /** Let the previous model's memory go before the next "before" reading. */
    private fun settle() {
        repeat(2) {
            Runtime.getRuntime().gc()
            System.runFinalization()
            Thread.sleep(150)
        }
    }

    private fun deviceInfo(): JSONObject {
        val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mem = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        return JSONObject().apply {
            put("manufacturer", Build.MANUFACTURER)
            put("model", Build.MODEL)
            put("device", Build.DEVICE)
            put("hardware", Build.HARDWARE)
            if (Build.VERSION.SDK_INT >= 31) {
                put("soc_manufacturer", Build.SOC_MANUFACTURER)
                put("soc_model", Build.SOC_MODEL)
            }
            put("abis", JSONArray(Build.SUPPORTED_ABIS.toList()))
            put("android", Build.VERSION.RELEASE)
            put("sdk_int", Build.VERSION.SDK_INT)
            put("cpu_cores", Runtime.getRuntime().availableProcessors())
            put("ram_total_mb", mem.totalMem / (1024 * 1024))
            put("is_emulator", isEmulator())
        }
    }

    private fun thermalStatus(): String {
        if (Build.VERSION.SDK_INT < 29) return "unknown (Android < 10)"
        val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
        return when (pm.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "none"
            PowerManager.THERMAL_STATUS_LIGHT -> "light"
            PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "severe"
            PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
            else -> "unknown"
        }
    }

    private fun procStatus(key: String): Long? = runCatching {
        File("/proc/self/status").readLines().first { it.startsWith("$key:") }
            .split(Regex("\\s+"))[1].toLong()
    }.getOrNull()
}

/** The Android Studio emulator runs on the PC's processor: its timings are not phone timings. */
fun isEmulator(): Boolean =
    Build.HARDWARE in setOf("ranchu", "goldfish") || Build.FINGERPRINT.startsWith("generic") ||
        Build.FINGERPRINT.contains("emulator") || Build.PRODUCT.contains("sdk")

fun percentile(sorted: DoubleArray, q: Double): Double {
    val pos = q * (sorted.size - 1)
    val lo = pos.toInt()
    val hi = minOf(lo + 1, sorted.size - 1)
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
}

fun cosine(a: FloatArray, b: FloatArray): Double {
    var dot = 0.0; var na = 0.0; var nb = 0.0
    for (i in a.indices) {
        dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]
    }
    return dot / (sqrt(na) * sqrt(nb))
}

fun round(x: Double, digits: Int = 4): Double {
    var f = 1.0
    repeat(digits) { f *= 10 }
    return Math.round(x * f) / f
}

fun utcNow(): String = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
    .apply { timeZone = TimeZone.getTimeZone("UTC") }.format(Date())
