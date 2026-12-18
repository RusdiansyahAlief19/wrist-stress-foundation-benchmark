package io.github.rusdiansyahalief19.wriststress.ui

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import io.github.rusdiansyahalief19.wriststress.Assets
import io.github.rusdiansyahalief19.wriststress.Benchmark
import io.github.rusdiansyahalief19.wriststress.MODELS
import io.github.rusdiansyahalief19.wriststress.ModelSpec
import io.github.rusdiansyahalief19.wriststress.modelFile
import io.github.rusdiansyahalief19.wriststress.validatePapagei
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private fun lastResultFile(ctx: Context) = File(ctx.filesDir, "last_benchmark.json")

private fun isLoaded(ctx: Context, spec: ModelSpec) = spec.bundled || modelFile(ctx, spec.file).isFile

/** Copies a picked PaPaGei-S file into the app, after checking that it is the right model. */
private fun importModel(ctx: Context, uri: Uri, target: String): String {
    val tmp = File(ctx.cacheDir, "import.onnx")
    ctx.contentResolver.openInputStream(uri)?.use { inp -> tmp.outputStream().use { inp.copyTo(it) } }
        ?: return "Could not open the file."
    val bytes = tmp.readBytes()
    val isInt8 = bytes.size < 10_000_000
    if (target == Assets.PAPAGEI_F32 && isInt8) return "This looks like the int8 file (${bytes.size / 1_000_000} MB). Pick papagei_s_window.onnx."
    if (target == Assets.PAPAGEI_INT8 && !isInt8) return "This looks like the float32 file (${bytes.size / 1_000_000} MB). Pick papagei_s_window_int8.onnx."
    return try {
        validatePapagei(bytes)
        tmp.copyTo(modelFile(ctx, target), overwrite = true)
        "Loaded $target."
    } catch (e: Exception) {
        "Not a PaPaGei-S window encoder: ${e.message}"
    } finally {
        tmp.delete()
    }
}

private fun saveToDownloads(ctx: Context, json: String): String {
    if (Build.VERSION.SDK_INT < 29) return "Saving needs Android 10 or later. Use Share instead."
    val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
    val name = "wrist-stress-benchmark-$stamp.json"
    val values = ContentValues().apply {
        put(MediaStore.Downloads.DISPLAY_NAME, name)
        put(MediaStore.Downloads.MIME_TYPE, "application/json")
        put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
    }
    val uri = ctx.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
        ?: return "Could not create the file in Downloads."
    ctx.contentResolver.openOutputStream(uri)?.use { it.write(json.toByteArray()) }
    return "Saved to Downloads/$name"
}

@Composable
fun BenchmarkScreen() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val clipboard = LocalClipboardManager.current
    val view = LocalView.current
    var running by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("") }
    var result by remember {
        mutableStateOf(lastResultFile(ctx).takeIf { it.isFile }?.let { runCatching { JSONObject(it.readText()) }.getOrNull() })
    }
    var loaded by remember { mutableStateOf(MODELS.associate { it.file to isLoaded(ctx, it) }) }
    var pickingFor by remember { mutableStateOf<String?>(null) }

    DisposableEffect(running) {
        view.keepScreenOn = running
        onDispose { view.keepScreenOn = false }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        val target = pickingFor
        if (uri != null && target != null) {
            scope.launch {
                status = "Checking the file…"
                status = withContext(Dispatchers.IO) { importModel(ctx, uri, target) }
                loaded = MODELS.associate { it.file to isLoaded(ctx, it) }
            }
        }
    }

    Column(
        Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 16.dp),
    ) {
        Text("BENCH\nMARK", style = Type.display)
        Spacer(Modifier.height(8.dp))
        Text(
            "Measures load time, latency per 60 s window and memory of each model on this phone, " +
                "with one thread and batch size 1, as on the PC. It also checks that the phone gives the same outputs as the PC.",
            style = Type.body,
        )

        SectionLabel("Models")
        MODELS.forEach { spec ->
            val ok = loaded[spec.file] == true
            Row(
                Modifier
                    .fillMaxWidth()
                    .padding(bottom = 8.dp)
                    .border(2.dp, Navy)
                    .padding(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text(spec.title, style = Type.heading)
                    Text(
                        when {
                            spec.bundled -> "Included in the app"
                            ok -> "Loaded: ${spec.file}"
                            else -> "Not loaded. Pick ${spec.file}"
                        },
                        style = Type.small,
                    )
                }
                if (!spec.bundled) {
                    Spacer(Modifier.width(8.dp))
                    FrameButton(if (ok) "REPLACE" else "PICK FILE", {
                        pickingFor = spec.file
                        picker.launch(arrayOf("*/*"))
                    }, enabled = !running)
                }
            }
        }
        Text(
            "PaPaGei-S is not included in the app: its weights come from the PaPaGei authors. " +
                "Copy the two .onnx files to the phone and pick them here once.",
            style = Type.small,
        )

        Spacer(Modifier.height(18.dp))
        BlockButton(
            if (running) "RUNNING…" else "RUN BENCHMARK",
            {
                running = true
                scope.launch {
                    val out = withContext(Dispatchers.Default) {
                        runCatching {
                            Benchmark(ctx) { msg -> scope.launch(Dispatchers.Main) { status = msg } }.run()
                        }
                    }
                    out.onSuccess {
                        result = it
                        lastResultFile(ctx).writeText(it.toString(1))
                        status = "Done."
                    }.onFailure { status = "Failed: ${it.message}" }
                    running = false
                }
            },
            Modifier.fillMaxWidth(), enabled = !running, star = true,
        )
        Spacer(Modifier.height(8.dp))
        Text(
            "Warm-up 10 runs, then 100 timed runs per model. Takes one to a few minutes. " +
                "Close other apps, keep the screen on, and let the phone cool down between runs.",
            style = Type.small,
        )
        if (status.isNotEmpty()) {
            Spacer(Modifier.height(8.dp))
            Text(status, style = Type.bodyStrong)
        }

        result?.let { r ->
            SectionLabel("Results")
            ResultTable(r)
            Spacer(Modifier.height(12.dp))
            val json = r.toString(1)
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FrameButton("SAVE", { status = saveToDownloads(ctx, json) }, Modifier.weight(1f), enabled = !running)
                FrameButton("SHARE", {
                    val send = Intent(Intent.ACTION_SEND).apply {
                        type = "text/plain"
                        putExtra(Intent.EXTRA_SUBJECT, "Wrist stress benchmark")
                        putExtra(Intent.EXTRA_TEXT, json)
                    }
                    ctx.startActivity(Intent.createChooser(send, "Share benchmark results"))
                }, Modifier.weight(1f), enabled = !running)
                FrameButton("COPY", {
                    clipboard.setText(AnnotatedString(json))
                    status = "Copied the results as JSON."
                }, Modifier.weight(1f), enabled = !running)
            }
        }
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
internal fun ResultTable(r: JSONObject) {
    val d = r.optJSONObject("device")
    if (d != null) {
        Text(
            "${d.optString("manufacturer")} ${d.optString("model")} · Android ${d.optString("android")} · " +
                "${d.optInt("cpu_cores")} cores · ${d.optLong("ram_total_mb")} MB RAM",
            style = Type.small,
        )
        Text("Started ${r.optString("started_utc")} (UTC) · thermal ${r.optString("thermal_status_start")} → ${r.optString("thermal_status_end")}", style = Type.small)
        if (d.optBoolean("is_emulator")) {
            Spacer(Modifier.height(6.dp))
            Text("EMULATOR: these timings come from the PC's processor, not from a phone.", style = Type.label)
        }
        Spacer(Modifier.height(8.dp))
    }
    val models = r.optJSONArray("models") ?: return
    for (i in 0 until models.length()) {
        val m = models.getJSONObject(i)
        Column(
            Modifier
                .fillMaxWidth()
                .padding(bottom = 8.dp)
                .border(2.dp, Navy)
                .padding(12.dp),
        ) {
            Text(m.optString("title"), style = Type.heading)
            if (m.has("skipped")) {
                Text("Skipped: ${m.optString("skipped")}", style = Type.small)
            } else {
                Metric("File", sizeText(m.optLong("bytes")))
                Metric("Load", ms(m.optDouble("load_ms")))
                Metric("Latency, median", ms(m.optDouble("latency_ms_median")))
                Metric("Latency, 90th percentile", ms(m.optDouble("latency_ms_p90")))
                Metric("Memory added (PSS)", String.format(Locale.US, "%.1f MB", m.optLong("pss_kb_increase") / 1024.0))
                val c = m.optJSONObject("check")
                if (c != null) {
                    if (c.has("windows_changed_vs_x86")) {
                        Metric("Same labels as the PC", "${c.optInt("windows") - c.optInt("windows_changed_vs_x86")} of ${c.optInt("windows")} windows")
                    }
                    if (c.has("cosine_to_x86_float32_min")) {
                        Metric("Cosine to PC float32, min", String.format(Locale.US, "%.6f", c.optDouble("cosine_to_x86_float32_min")))
                    }
                    if (c.has("cosine_to_x86_int8_min")) {
                        Metric("Cosine to PC int8, min", String.format(Locale.US, "%.6f", c.optDouble("cosine_to_x86_int8_min")))
                    }
                }
            }
        }
    }
}

@Composable
private fun Metric(name: String, value: String) {
    Row(Modifier.fillMaxWidth().padding(top = 4.dp)) {
        Text(name, style = Type.small, modifier = Modifier.weight(1f))
        Text(value, style = Type.number)
    }
}

private fun ms(x: Double) = when {
    x < 0.1 -> String.format(Locale.US, "%.4f ms", x)
    x < 10 -> String.format(Locale.US, "%.2f ms", x)
    else -> String.format(Locale.US, "%.1f ms", x)
}

private fun sizeText(bytes: Long) = when {
    bytes >= 1_000_000 -> String.format(Locale.US, "%.1f MB", bytes / 1e6)
    else -> String.format(Locale.US, "%.1f kB", bytes / 1e3)
}
