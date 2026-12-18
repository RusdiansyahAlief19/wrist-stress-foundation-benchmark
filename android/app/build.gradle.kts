plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// Same ONNX Runtime version as the x86 measurements in results/exp3_onnx_export.json
val ortVersion = "1.29.0"

android {
    namespace = "io.github.rusdiansyahalief19.wriststress"
    compileSdk = 35

    defaultConfig {
        applicationId = "io.github.rusdiansyahalief19.wriststress"
        minSdk = 26
        targetSdk = 35
        versionCode = 2
        versionName = "0.1.1"
        buildConfigField("String", "ORT_VERSION", "\"$ortVersion\"")
        // 64-bit ARM by default: almost every phone in use. For the Android Studio emulator on a PC:
        // ./gradlew assembleRelease -Pabi=x86_64
        ndk { abiFilters += (findProperty("abi") as String? ?: "arm64-v8a").split(",") }
    }

    buildTypes {
        release {
            // Benchmarks run on the release build (not debuggable). It is signed with the debug key
            // so that it can be installed directly; it is not meant for an app store.
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    packaging {
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
        // Compress the native libraries in the APK (about 40 MB -> under 20 MB to download);
        // Android unpacks them once at install.
        jniLibs.useLegacyPackaging = true
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:$ortVersion")
}
