package io.github.rusdiansyahalief19.wriststress.ui

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.content.Context
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import io.github.rusdiansyahalief19.wriststress.Assets
import io.github.rusdiansyahalief19.wriststress.DemoSession
import io.github.rusdiansyahalief19.wriststress.mcc
import io.github.rusdiansyahalief19.wriststress.sessionOptions
import kotlinx.coroutines.delay
import java.nio.FloatBuffer
import java.util.Locale

/** F3 + logistic regression (trained on WESAD only), run on the phone for every window of the demo session. */
class DemoClassifier(ctx: Context, demo: DemoSession) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session = env.createSession(Assets.bytes(ctx, Assets.CLASSIC_LR), sessionOptions())
    private val input = session.inputNames.first()
    private val nFeatures = demo.windows.first().features.size
    val labels: IntArray
    val pStress: FloatArray

    init {
        val all = FloatArray(demo.windows.size * nFeatures)
        demo.windows.forEachIndexed { i, w -> w.features.copyInto(all, i * nFeatures) }
        val shape = longArrayOf(demo.windows.size.toLong(), nFeatures.toLong())
        val out: Pair<IntArray, FloatArray> = OnnxTensor.createTensor(env, FloatBuffer.wrap(all), shape).use { x ->
            session.run(mapOf(input to x)).use { r ->
                @Suppress("UNCHECKED_CAST")
                val probs = r.get(1).value as Array<FloatArray>
                Pair((r.get(0).value as LongArray).map { it.toInt() }.toIntArray(), probs.map { it[1] }.toFloatArray())
            }
        }
        labels = out.first
        pStress = out.second
    }

    /** Wall time of one classification of one window, in ms (median of 20 runs). */
    fun timeOne(features: FloatArray): Double {
        val times = OnnxTensor.createTensor(env, FloatBuffer.wrap(features), longArrayOf(1, nFeatures.toLong())).use { x ->
            DoubleArray(20) {
                val t = System.nanoTime()
                session.run(mapOf(input to x)).close()
                (System.nanoTime() - t) / 1e6
            }
        }
        times.sort()
        return times[times.size / 2]
    }

    override fun close() = session.close()
}

private fun mmss(seconds: Double): String {
    val s = seconds.toInt()
    return String.format(Locale.US, "%d:%02d", s / 60, s % 60)
}

@Composable
fun DemoScreen(demo: DemoSession, model: DemoClassifier) =
    DemoScreen(demo, model.labels, model.pStress, model::timeOne)

/** [labels] and [pStress] per window; [timeOne] times one classification on the phone. */
@Composable
fun DemoScreen(
    demo: DemoSession, labels: IntArray, pStress: FloatArray, timeOne: (FloatArray) -> Double, initialIndex: Int = 0,
) {
    val n = demo.windows.size
    var index by rememberSaveable { mutableIntStateOf(initialIndex) }
    var playing by remember { mutableStateOf(false) }
    val w = demo.windows[index]
    val truth = remember(demo) { demo.windows.map { it.y }.toIntArray() }
    val sessionMcc = remember(demo) { mcc(truth, labels) }
    val agreeAll = remember(demo) { truth.indices.count { truth[it] == labels[it] } }
    val ms = remember(index) { timeOne(w.features) }

    LaunchedEffect(playing) {
        while (playing) {
            delay(900)
            index = (index + 1) % n
        }
    }

    Column(
        Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 16.dp),
    ) {
        Text("STRESS\nCHECK", style = Type.display)
        Spacer(Modifier.height(8.dp))
        Text(
            "A replay of one recorded session (subject ${demo.subject}, Wearable Device Dataset). " +
                "Each ${demo.windowS} s window is classified on this phone.",
            style = Type.body,
        )
        Spacer(Modifier.height(16.dp))
        RetroMonitor(w.bvp, "PULSE · BVP · LAST ${demo.bvpSeconds} s", Modifier.fillMaxWidth().aspectRatio(1.18f))
        Spacer(Modifier.height(10.dp))
        TraceBox(w.eda, "SKIN CONDUCTANCE · EDA · ${demo.edaSeconds} s", Modifier.fillMaxWidth())
        Spacer(Modifier.height(14.dp))
        ResultBlock(
            index = index, n = n, start = w.tStart, length = demo.windowS.toDouble(),
            stress = labels[index] == 1, p = pStress[index], phase = w.phase,
            agrees = labels[index] == w.y,
        )
        Spacer(Modifier.height(16.dp))
        Timeline(labels, truth, index, { index = it; playing = false }, Modifier.fillMaxWidth())
        Spacer(Modifier.height(14.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
            FrameButton("PREV", { playing = false; index = (index - 1 + n) % n }, Modifier.weight(1f))
            BlockButton(if (playing) "PAUSE" else "PLAY", { playing = !playing }, Modifier.weight(1.4f), star = !playing)
            FrameButton("NEXT", { playing = false; index = (index + 1) % n }, Modifier.weight(1f))
        }
        SectionLabel("Whole session")
        Text(
            "$agreeAll of $n windows agree with the recorded phase. " +
                String.format(Locale.US, "MCC %.3f over the session (0.345 over all 1,603 windows of the dataset). ", sessionMcc) +
                "The model was trained on WESAD only and never saw this dataset.",
            style = Type.body,
        )
        Spacer(Modifier.height(8.dp))
        Text(
            String.format(Locale.US, "Classifier time for this window on this phone: %.3f ms. ", ms) +
                "The features were computed in Python beforehand; the phone runs the classifier.",
            style = Type.small,
        )
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun ResultBlock(
    index: Int, n: Int, start: Double, length: Double, stress: Boolean, p: Float, phase: String, agrees: Boolean,
) {
    val fg = if (stress) Cream else Navy
    Box(
        Modifier
            .fillMaxWidth()
            .background(if (stress) Navy else Cream)
            .border(3.dp, Navy)
            .padding(18.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text("WINDOW ${index + 1} OF $n · ${mmss(start)}–${mmss(start + length)}", style = Type.label.copy(color = fg))
                Spacer(Modifier.height(4.dp))
                Text(if (stress) "STRESS" else "NO STRESS", style = Type.display.copy(color = fg))
                Text(String.format(Locale.US, "Stress probability %.2f", p), style = Type.bodyStrong.copy(color = fg))
                Text(
                    "Recorded phase: $phase · " + if (agrees) "✓ model agrees" else "✗ model disagrees",
                    style = Type.body.copy(color = fg),
                )
            }
            if (stress) Starburst(Modifier.size(64.dp), Cream)
        }
    }
}
