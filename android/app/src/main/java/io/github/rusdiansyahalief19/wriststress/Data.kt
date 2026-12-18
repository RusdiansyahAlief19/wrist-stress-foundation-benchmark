package io.github.rusdiansyahalief19.wriststress

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/** Files written by src/app_assets.py into the app's assets. */
object Assets {
    const val CLASSIC_LR = "stress_F3_LogisticRegression.onnx"
    const val CLASSIC_SVM = "stress_F3_SVM.onnx"
    const val PAPAGEI_F32 = "papagei_s_window.onnx"
    const val PAPAGEI_INT8 = "papagei_s_window_int8.onnx"
    const val SEGMENTS_PER_WINDOW = 6
    const val SEGMENT_LENGTH = 1250
    const val EMBEDDING = 512

    fun bytes(ctx: Context, name: String): ByteArray = ctx.assets.open(name).use { it.readBytes() }

    fun floats(ctx: Context, name: String): FloatArray {
        val fb = ByteBuffer.wrap(bytes(ctx, name)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(fb.remaining()).also { fb.get(it) }
    }

    fun json(ctx: Context, name: String): JSONObject =
        JSONObject(ctx.assets.open(name).bufferedReader().use { it.readText() })
}

/** F3 features of all 1,603 windows and the labels and probabilities ONNX Runtime gave on x86. */
class ClassicData(ctx: Context) {
    val reference = Assets.json(ctx, "classic_reference.json")
    val nWindows = reference.getInt("n_windows")
    val nFeatures = reference.getInt("n_features")
    val features = Assets.floats(ctx, "classic_features.bin").also {
        check(it.size == nWindows * nFeatures) { "classic_features.bin has ${it.size} values" }
    }

    fun referenceLabels(model: String): IntArray =
        reference.getJSONObject("models").getJSONObject(model).getJSONArray("label").toIntArray()

    fun referenceProbabilities(model: String): FloatArray =
        reference.getJSONObject("models").getJSONObject(model).getJSONArray("p_stress").toFloatArray()

    fun window(i: Int): FloatArray = features.copyOfRange(i * nFeatures, (i + 1) * nFeatures)
}

/** PaPaGei-S input of 30 windows and their float32 and int8 embeddings from ONNX Runtime on x86. */
class PapageiData(ctx: Context) {
    private val perWindow = Assets.SEGMENTS_PER_WINDOW * Assets.SEGMENT_LENGTH
    val segments = Assets.floats(ctx, "papagei_segments.bin")
    val nWindows = segments.size / perWindow
    private val reference = Assets.floats(ctx, "papagei_reference.bin")

    fun window(i: Int): FloatArray = segments.copyOfRange(i * perWindow, (i + 1) * perWindow)

    /** row 0: float32 model, row 1: int8 model */
    fun referenceEmbedding(row: Int, i: Int): FloatArray {
        val start = (row * nWindows + i) * Assets.EMBEDDING
        return reference.copyOfRange(start, start + Assets.EMBEDDING)
    }
}

data class DemoWindow(
    val tStart: Double,
    val phase: String,
    val y: Int,
    val features: FloatArray,
    val bvp: FloatArray,
    val eda: FloatArray,
)

class DemoSession(
    val subject: String,
    val windowS: Int,
    val stepS: Int,
    val bvpSeconds: Int,
    val edaSeconds: Int,
    val windows: List<DemoWindow>,
)

fun loadDemo(ctx: Context): DemoSession {
    val o = Assets.json(ctx, "demo.json")
    val arr = o.getJSONArray("windows")
    val windows = (0 until arr.length()).map { i ->
        val w = arr.getJSONObject(i)
        DemoWindow(
            tStart = w.getDouble("t_start"),
            phase = w.getString("phase"),
            y = w.getInt("y"),
            features = w.getJSONArray("features").toFloatArray(),
            bvp = w.getJSONArray("bvp").toFloatArray(),
            eda = w.getJSONArray("eda").toFloatArray(),
        )
    }
    val traces = o.getJSONObject("trace_s")
    return DemoSession(
        o.getString("subject"), o.getInt("window_s"), o.getInt("step_s"),
        traces.getInt("bvp"), traces.getInt("eda"), windows,
    )
}

/** Null (a feature that could not be computed) becomes NaN; the model's imputer fills it. */
fun JSONArray.toFloatArray(): FloatArray =
    FloatArray(length()) { if (isNull(it)) Float.NaN else getDouble(it).toFloat() }

fun JSONArray.toIntArray(): IntArray = IntArray(length()) { getInt(it) }

/** Matthews correlation coefficient for binary labels (0 when a row or column of the table is empty). */
fun mcc(y: IntArray, p: IntArray): Double {
    var tp = 0.0; var tn = 0.0; var fp = 0.0; var fn = 0.0
    for (i in y.indices) {
        when {
            y[i] == 1 && p[i] == 1 -> tp++
            y[i] == 0 && p[i] == 0 -> tn++
            y[i] == 0 && p[i] == 1 -> fp++
            else -> fn++
        }
    }
    val d = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return if (d == 0.0) 0.0 else (tp * tn - fp * fn) / d
}

/** PaPaGei-S models are not bundled: the user picks the files and the app keeps a copy here. */
fun modelFile(ctx: Context, name: String): File = File(File(ctx.filesDir, "models").apply { mkdirs() }, name)
