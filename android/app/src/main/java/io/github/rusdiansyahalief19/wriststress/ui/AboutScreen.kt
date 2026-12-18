package io.github.rusdiansyahalief19.wriststress.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import io.github.rusdiansyahalief19.wriststress.BuildConfig

@Composable
fun AboutScreen() {
    Column(
        Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 16.dp),
    ) {
        Text("ABOUT", style = Type.display)
        Spacer(Modifier.height(8.dp))
        Text(
            "This app is the phone part of a benchmark that compares frozen PaPaGei-S embeddings with classic heart rate " +
                "variability and electrodermal activity features for stress detection from a wrist device (Empatica E4).",
            style = Type.body,
        )
        SectionLabel("What runs on the phone")
        Text(
            "The exported ONNX models run with ONNX Runtime ${BuildConfig.ORT_VERSION}. The classic models take 50 features " +
                "per 60 s window; the PaPaGei-S encoder takes six 10 s pulse segments at 125 Hz. Feature extraction and pulse " +
                "preprocessing were done in Python beforehand and are not part of the phone timings.",
            style = Type.body,
        )
        SectionLabel("Data")
        Text(
            "Features, pulse segments and traces come from the Wearable Device Dataset (Hongn et al., PhysioNet 2025, " +
                "doi:10.13026/he0v-tf17), used under the Open Data Commons Attribution License v1.0. " +
                "No WESAD data are included. The classic models were trained on WESAD (Schmidt et al., ICMI 2018).",
            style = Type.body,
        )
        SectionLabel("Models")
        Text(
            "PaPaGei-S: Pillai et al., ICLR 2025, code under the BSD 3-Clause License. Its weights are not included in the app.",
            style = Type.body,
        )
        SectionLabel("Not a medical device")
        Text("This is a research prototype. It does not diagnose or monitor stress.", style = Type.body)
        SectionLabel("Source")
        Text(
            "github.com/RusdiansyahAlief19/wrist-stress-foundation-benchmark (MIT licence). " +
                "Fonts: Anton and Hanken Grotesk, SIL Open Font License 1.1. Version ${BuildConfig.VERSION_NAME}.",
            style = Type.body,
        )
        Spacer(Modifier.height(24.dp))
    }
}
