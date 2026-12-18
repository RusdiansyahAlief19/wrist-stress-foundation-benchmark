package io.github.rusdiansyahalief19.wriststress.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** The 12-point burst of the slide template. */
@Composable
fun Starburst(modifier: Modifier = Modifier, color: Color = Navy) {
    Canvas(modifier) { drawPath(starPath(center, size.minDimension / 2f), color) }
}

fun starPath(c: Offset, r: Float, points: Int = 12): Path = Path().apply {
    for (i in 0 until points * 2) {
        val a = (PI * i / points - PI / 2).toFloat()
        val rr = when {
            i % 2 == 1 -> r * 0.42f
            i % 4 == 2 -> r * 0.8f
            else -> r
        }
        val p = Offset(c.x + rr * cos(a), c.y + rr * sin(a))
        if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y)
    }
    close()
}

/** Halftone shading: dots that grow towards the lower right, as on the template's printed computers. */
fun DrawScope.halftone(area: Rect, color: Color, step: Float) {
    var y = area.top + step / 2
    while (y < area.bottom) {
        var x = area.left + step / 2
        while (x < area.right) {
            val t = ((x - area.left) / area.width * 0.45f + (y - area.top) / area.height * 0.55f)
            val r = step * 0.48f * (t * t * t)
            if (r > 0.35f) drawCircle(color, r, Offset(x, y))
            x += step
        }
        y += step
    }
}

/** A drawn retro monitor whose screen shows a signal trace. */
@Composable
fun RetroMonitor(trace: FloatArray, caption: String, modifier: Modifier = Modifier) {
    val measurer = rememberTextMeasurer()
    Canvas(modifier.semantics { contentDescription = "$caption, drawn on a retro computer screen" }) {
        val w = size.width
        val h = size.height
        val line = 2.5.dp.toPx()
        val body = Rect(w * 0.04f, 0f, w * 0.96f, h * 0.74f)
        val bodyPath = Path().apply { addRoundRect(RoundRect(body, CornerRadius(w * 0.05f))) }
        drawPath(bodyPath, Cream)
        clipPath(bodyPath) { halftone(body, Navy.copy(alpha = 0.55f), 5.dp.toPx()) }
        drawPath(bodyPath, Navy, style = Stroke(line))

        // neck and base
        val neck = Rect(w * 0.41f, body.bottom, w * 0.59f, h * 0.82f)
        drawRect(Cream, neck.topLeft, neck.size)
        drawRect(Navy, neck.topLeft, neck.size, style = Stroke(line))
        val base = Path().apply {
            moveTo(w * 0.26f, h * 0.82f); lineTo(w * 0.74f, h * 0.82f)
            lineTo(w * 0.8f, h * 0.97f); lineTo(w * 0.2f, h * 0.97f); close()
        }
        drawPath(base, Cream)
        clipPath(base) { halftone(Rect(w * 0.2f, h * 0.82f, w * 0.8f, h * 0.97f), Navy.copy(alpha = 0.5f), 5.dp.toPx()) }
        drawPath(base, Navy, style = Stroke(line, join = StrokeJoin.Round))

        // drive slot and power light
        drawRoundRect(Navy, Offset(w * 0.6f, h * 0.645f), Size(w * 0.25f, h * 0.025f), CornerRadius(4f))
        drawCircle(Navy, w * 0.018f, Offset(w * 0.16f, h * 0.657f))

        // screen with the trace
        val screen = Rect(w * 0.12f, h * 0.07f, w * 0.88f, h * 0.6f)
        drawRoundRect(CrtScreen, screen.topLeft, screen.size, CornerRadius(w * 0.035f))
        drawRoundRect(Navy, screen.topLeft, screen.size, CornerRadius(w * 0.035f), style = Stroke(line))
        val inner = Rect(screen.left + w * 0.04f, screen.top + h * 0.1f, screen.right - w * 0.04f, screen.bottom - h * 0.05f)
        var sy = screen.top + 3f
        while (sy < screen.bottom) {
            drawLine(Color.White.copy(alpha = 0.05f), Offset(screen.left + 4f, sy), Offset(screen.right - 4f, sy), 1f)
            sy += 3.dp.toPx()
        }
        drawTrace(trace, inner, CrtTrace, 2.dp.toPx(), clamp = 3f)
        drawText(
            measurer, caption, Offset(screen.left + w * 0.04f, screen.top + h * 0.025f),
            TextStyle(fontFamily = Hanken, fontSize = 10.sp, letterSpacing = 1.2.sp, color = CrtTrace.copy(alpha = 0.85f)),
        )
    }
}

/** Polyline of a z-scored trace, values clipped to +-clamp. */
fun DrawScope.drawTrace(trace: FloatArray, area: Rect, color: Color, width: Float, clamp: Float) {
    if (trace.size < 2) return
    val path = Path()
    for (i in trace.indices) {
        val v = trace[i].coerceIn(-clamp, clamp)
        val x = area.left + area.width * i / (trace.size - 1)
        val y = area.center.y - v / clamp * area.height / 2
        if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
    }
    drawPath(path, color, style = Stroke(width, cap = StrokeCap.Round, join = StrokeJoin.Round))
}

/** Small boxed chart for a second signal. */
@Composable
fun TraceBox(trace: FloatArray, caption: String, modifier: Modifier = Modifier) {
    Column(modifier.border(2.dp, Navy).padding(10.dp)) {
        Text(caption, style = Type.label)
        Spacer(Modifier.height(6.dp))
        Canvas(Modifier.fillMaxWidth().height(54.dp).semantics { contentDescription = caption }) {
            drawLine(Navy.copy(alpha = 0.2f), Offset(0f, size.height / 2), Offset(size.width, size.height / 2), 1f)
            drawTrace(trace, Rect(0f, 0f, size.width, size.height), Navy, 2.dp.toPx(), clamp = 3f)
        }
    }
}

/**
 * One cell per window. Top row: the model said stress. Bottom row: the window is in a stress phase.
 * The current window is framed. Tap a cell to jump to it.
 */
@Composable
fun Timeline(predicted: IntArray, truth: IntArray, current: Int, onSelect: (Int) -> Unit, modifier: Modifier = Modifier) {
    val n = predicted.size
    Row(modifier, verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.width(58.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("MODEL", style = Type.label, modifier = Modifier.height(18.dp))
            Text("TRUE", style = Type.label, modifier = Modifier.height(18.dp))
        }
        Canvas(
            Modifier
                .weight(1f)
                .height(52.dp)
                .semantics { contentDescription = "Timeline of $n windows, window ${current + 1} selected" }
                .pointerInput(n) {
                    detectTapGestures { p -> onSelect((p.x / size.width * n).toInt().coerceIn(0, n - 1)) }
                },
        ) {
            val cw = size.width / n
            val rowH = 18.dp.toPx()
            val gap = 10.dp.toPx()
            val top = (size.height - 2 * rowH - gap) / 2
            for (i in 0 until n) {
                val x = i * cw
                drawRect(Navy.copy(alpha = 0.1f), Offset(x, top), Size(cw, rowH))
                drawRect(Navy.copy(alpha = 0.1f), Offset(x, top + rowH + gap), Size(cw, rowH))
                if (predicted[i] == 1) drawRect(Navy, Offset(x, top), Size(cw, rowH))
                if (truth[i] == 1) drawRect(Navy, Offset(x, top + rowH + gap), Size(cw, rowH))
            }
            val x = current * cw
            val pad = 3.dp.toPx()
            drawRect(Ink, Offset(x - pad, top - pad), Size(cw + 2 * pad, 2 * rowH + gap + 2 * pad), style = Stroke(2.dp.toPx()))
        }
    }
}

/** Navy block button with cream Anton text, as the filled boxes of the template. */
@Composable
fun BlockButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, star: Boolean = false) {
    Row(
        modifier
            .background(if (enabled) Navy else Navy.copy(alpha = 0.35f))
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 18.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        if (star) {
            Starburst(Modifier.size(20.dp), Cream)
            Spacer(Modifier.width(10.dp))
        }
        Text(text, style = Type.heading.copy(color = Cream))
    }
}

/** Outlined button: the template's thin navy frames. */
@Composable
fun FrameButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) {
    Box(
        modifier
            .border(2.dp, if (enabled) Navy else Navy.copy(alpha = 0.35f))
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 10.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(text, style = Type.label.copy(color = if (enabled) Navy else Navy.copy(alpha = 0.35f)))
    }
}

@Composable
fun SectionLabel(text: String, modifier: Modifier = Modifier, top: Dp = 22.dp) {
    Row(modifier.padding(top = top, bottom = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        Starburst(Modifier.size(14.dp))
        Spacer(Modifier.width(8.dp))
        Text(text.uppercase(), style = Type.label)
    }
}
