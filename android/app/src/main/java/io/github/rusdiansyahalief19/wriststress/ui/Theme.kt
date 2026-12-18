package io.github.rusdiansyahalief19.wriststress.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import io.github.rusdiansyahalief19.wriststress.R

// Two-colour palette and type of the "retro computer" slide template: navy on cream.
val Navy = Color(0xFF243772)
val Cream = Color(0xFFFFFEF9)
val Ink = Color(0xFF15182A)
val CrtScreen = Color(0xFF0E1433)
val CrtTrace = Color(0xFFE8EEFF)

val Anton = FontFamily(Font(R.font.anton))
val Hanken = FontFamily(
    Font(R.font.hanken_regular, FontWeight.Normal),
    Font(R.font.hanken_semibold, FontWeight.SemiBold),
    Font(R.font.hanken_extrabold, FontWeight.ExtraBold),
)

object Type {
    val display = TextStyle(fontFamily = Anton, fontSize = 46.sp, lineHeight = 48.sp, color = Navy)
    val title = TextStyle(fontFamily = Anton, fontSize = 24.sp, lineHeight = 28.sp, color = Navy)
    val heading = TextStyle(fontFamily = Anton, fontSize = 18.sp, lineHeight = 22.sp, color = Navy)
    val label = TextStyle(
        fontFamily = Hanken, fontWeight = FontWeight.ExtraBold, fontSize = 11.sp,
        letterSpacing = 1.4.sp, color = Navy,
    )
    val body = TextStyle(fontFamily = Hanken, fontSize = 15.sp, lineHeight = 21.sp, color = Ink)
    val bodyStrong = body.copy(fontWeight = FontWeight.SemiBold)
    val small = TextStyle(fontFamily = Hanken, fontSize = 12.sp, lineHeight = 17.sp, color = Ink.copy(alpha = 0.78f))
    val number = TextStyle(
        fontFamily = Hanken, fontWeight = FontWeight.SemiBold, fontSize = 14.sp,
        fontFeatureSettings = "tnum", color = Ink,
    )
}

@Composable
fun WristStressTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = lightColorScheme(
            primary = Navy, onPrimary = Cream, background = Cream, onBackground = Ink,
            surface = Cream, onSurface = Ink,
        ),
        content = content,
    )
}
