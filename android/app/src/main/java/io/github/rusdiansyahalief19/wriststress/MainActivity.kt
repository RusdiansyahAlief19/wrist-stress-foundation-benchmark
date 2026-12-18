package io.github.rusdiansyahalief19.wriststress

import android.graphics.Color.TRANSPARENT
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import io.github.rusdiansyahalief19.wriststress.ui.AboutScreen
import io.github.rusdiansyahalief19.wriststress.ui.BenchmarkScreen
import io.github.rusdiansyahalief19.wriststress.ui.Cream
import io.github.rusdiansyahalief19.wriststress.ui.DemoClassifier
import io.github.rusdiansyahalief19.wriststress.ui.DemoScreen
import io.github.rusdiansyahalief19.wriststress.ui.Navy
import io.github.rusdiansyahalief19.wriststress.ui.Starburst
import io.github.rusdiansyahalief19.wriststress.ui.Type
import io.github.rusdiansyahalief19.wriststress.ui.WristStressTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.light(TRANSPARENT, TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Navy.toArgb()),
        )
        setContent { WristStressTheme { App() } }
    }
}

private val TABS = listOf("DEMO", "BENCHMARK", "ABOUT")

@Composable
fun App() {
    val ctx = LocalContext.current
    var tab by rememberSaveable { mutableIntStateOf(0) }
    val demo = remember { loadDemo(ctx) }
    val classifier = remember { DemoClassifier(ctx, demo) }
    DisposableEffect(Unit) { onDispose { classifier.close() } }
    AppScaffold(tab, { tab = it }) {
        when (tab) {
            0 -> DemoScreen(demo, classifier)
            1 -> BenchmarkScreen()
            else -> AboutScreen()
        }
    }
}

/** Top bar, a navy rule, the screen, and the navy tab band at the bottom. */
@Composable
fun AppScaffold(tab: Int, onTab: (Int) -> Unit, content: @Composable () -> Unit) {
    Column(Modifier.fillMaxSize().background(Cream)) {
        Row(
            Modifier
                .fillMaxWidth()
                .windowInsetsPadding(WindowInsets.statusBars)
                .padding(horizontal = 20.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Starburst(Modifier.size(22.dp))
            Spacer(Modifier.width(10.dp))
            Text("WRIST STRESS", style = Type.title, modifier = Modifier.weight(1f))
            Box(Modifier.border(2.dp, Navy).padding(horizontal = 10.dp, vertical = 5.dp)) {
                Text("ON-DEVICE", style = Type.label)
            }
        }
        Box(Modifier.fillMaxWidth().height(3.dp).background(Navy))
        Box(Modifier.weight(1f)) { content() }
        Row(
            Modifier
                .fillMaxWidth()
                .background(Navy)
                .windowInsetsPadding(WindowInsets.navigationBars)
                .height(60.dp)
                .padding(horizontal = 8.dp, vertical = 8.dp),
        ) {
            TABS.forEachIndexed { i, label ->
                val selected = i == tab
                Box(
                    Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .padding(horizontal = 4.dp)
                        .background(if (selected) Cream else Navy)
                        .clickable(role = Role.Tab) { onTab(i) },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(label, style = Type.heading.copy(color = if (selected) Navy else Cream))
                }
            }
        }
    }
}
