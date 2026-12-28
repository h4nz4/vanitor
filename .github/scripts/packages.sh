#!/usr/bin/env bash
# Point the Homebrew tap, the Scoop bucket and winget at a published release.
#
#   packages.sh VERSION            update all three (needs gh logged in with push access)
#   packages.sh VERSION --dry-run  only write the files, into ./packages-out
#
# Safe to run again: unchanged files are not committed, and a winget branch that
# already exists for this version is left alone.
set -euo pipefail

v=${1:?usage: packages.sh VERSION [--dry-run]}
v=${v#v}
dry=${2:-}
repo=h4nz4/vanitor
url=https://github.com/$repo/releases/download/v$v
out=$PWD/packages-out
rm -rf "$out"
mkdir -p "$out"

gh release download "v$v" --repo "$repo" -p SHA256SUMS.txt -D "$out"
sum() {
  local s
  s=$(awk -v f="vanitor-v$v-$1" '$2 == f { print $1 }' "$out/SHA256SUMS.txt")
  [ ${#s} -eq 64 ] || { echo "no checksum for vanitor-v$v-$1" >&2; exit 1; }
  echo "$s"
}
mac=$(sum macos-arm64.tar.gz)
linux=$(sum linux-x64.tar.gz)
win=$(sum windows-x64.zip)
date=$(gh release view "v$v" --repo "$repo" --json publishedAt -q '.publishedAt[:10]')

mkdir -p "$out/tap/Formula" "$out/bucket/bucket" "$out/winget/manifests/h/h4nz4/vanitor/$v"

cat > "$out/tap/Formula/vanitor.rb" <<EOF
class Vanitor < Formula
  desc "Fast vanity address generator for Tor v3 onion services (CPU and GPU)"
  homepage "https://github.com/h4nz4/vanitor"
  version "$v"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "$url/vanitor-v$v-macos-arm64.tar.gz"
      sha256 "$mac"
    end
  end

  on_linux do
    on_intel do
      url "$url/vanitor-v$v-linux-x64.tar.gz"
      sha256 "$linux"
    end
  end

  def install
    bin.install "vanitor"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/vanitor -V")
    system bin/"vanitor", "-q", "-n", "1", "-d", testpath/"keys", "ab"
    assert_predicate Dir[testpath/"keys/ab*.onion/hs_ed25519_secret_key"].first, :present?
  end
end
EOF

cat > "$out/bucket/bucket/vanitor.json" <<EOF
{
    "version": "$v",
    "description": "Fast vanity address generator for Tor v3 onion services (CPU and GPU)",
    "homepage": "https://github.com/h4nz4/vanitor",
    "license": "MIT|Apache-2.0",
    "architecture": {
        "64bit": {
            "url": "$url/vanitor-v$v-windows-x64.zip",
            "hash": "$win",
            "extract_dir": "vanitor-v$v-windows-x64"
        }
    },
    "bin": "vanitor.exe",
    "checkver": "github",
    "autoupdate": {
        "architecture": {
            "64bit": {
                "url": "https://github.com/h4nz4/vanitor/releases/download/v\$version/vanitor-v\$version-windows-x64.zip",
                "extract_dir": "vanitor-v\$version-windows-x64"
            }
        },
        "hash": {
            "url": "\$baseurl/SHA256SUMS.txt"
        }
    }
}
EOF

w=$out/winget/manifests/h/h4nz4/vanitor/$v
cat > "$w/h4nz4.vanitor.yaml" <<EOF
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.version.1.28.0.schema.json

PackageIdentifier: h4nz4.vanitor
PackageVersion: $v
DefaultLocale: en-US
ManifestType: version
ManifestVersion: 1.28.0
EOF

cat > "$w/h4nz4.vanitor.installer.yaml" <<EOF
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.installer.1.28.0.schema.json

PackageIdentifier: h4nz4.vanitor
PackageVersion: $v
InstallerType: zip
NestedInstallerType: portable
ReleaseDate: $date
Installers:
- Architecture: x64
  NestedInstallerFiles:
  - RelativeFilePath: vanitor-v$v-windows-x64\\vanitor.exe
    PortableCommandAlias: vanitor
  InstallerUrl: $url/vanitor-v$v-windows-x64.zip
  InstallerSha256: ${win^^}
  Dependencies:
    PackageDependencies:
    - PackageIdentifier: Microsoft.VCRedist.2015+.x64
ManifestType: installer
ManifestVersion: 1.28.0
EOF

cat > "$w/h4nz4.vanitor.locale.en-US.yaml" <<EOF
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.defaultLocale.1.28.0.schema.json

PackageIdentifier: h4nz4.vanitor
PackageVersion: $v
PackageLocale: en-US
Publisher: h4nz4
PublisherUrl: https://github.com/h4nz4
PublisherSupportUrl: https://github.com/h4nz4/vanitor/issues
Author: h4nz4
PackageName: vanitor
PackageUrl: https://github.com/h4nz4/vanitor
License: MIT OR Apache-2.0
LicenseUrl: https://github.com/h4nz4/vanitor#license
ShortDescription: Fast vanity address generator for Tor v3 onion services, on CPU or GPU
Description: |-
  vanitor finds Tor v3 onion addresses that start with the name you choose. It runs on the GPU
  through OpenCL or on every CPU core with AVX2, and uses the same options and key files as mkp224o.
Moniker: vanitor
Tags:
- tor
- onion
- vanity-address
- ed25519
- gpu
- rust
ReleaseNotesUrl: https://github.com/h4nz4/vanitor/releases/tag/v$v
ManifestType: defaultLocale
ManifestVersion: 1.28.0
EOF

if [ "$dry" = --dry-run ]; then
  echo "dry run: files are in $out"
  exit 0
fi

git_id=(-c user.name=h4nz4 -c user.email=18464660+h4nz4@users.noreply.github.com)

# Homebrew tap and Scoop bucket: commit straight to main.
push() { # repo, source dir
  local dir=$out/clone-${1#*/}
  gh repo clone "$1" "$dir" -- -q --depth 1
  cp -r "$2"/. "$dir"/
  if git -C "$dir" diff --quiet; then
    echo "$1: already at $v"
  else
    git -C "$dir" "${git_id[@]}" commit -qam "Update vanitor to $v"
    git -C "$dir" push -q origin HEAD
    echo "$1: updated to $v"
  fi
}
push h4nz4/homebrew-tap "$out/tap"
push h4nz4/scoop-bucket "$out/bucket"

# winget: a branch on the fork with the three manifests, then a pull request.
fork=h4nz4/winget-pkgs
branch=h4nz4.vanitor-$v
if gh api "repos/$fork/branches/$branch" >/dev/null 2>&1; then
  echo "winget: branch $branch exists, skipping"
  exit 0
fi
base=$(gh api repos/microsoft/winget-pkgs/git/ref/heads/master -q .object.sha)
gh api "repos/$fork/git/refs" -f ref="refs/heads/$branch" -f sha="$base" >/dev/null
for f in "$w"/*.yaml; do
  path=manifests/h/h4nz4/vanitor/$v/$(basename "$f")
  gh api -X PUT "repos/$fork/contents/$path" -f branch="$branch" \
    -f message="New version: h4nz4.vanitor version $v" -f content="$(base64 -w0 "$f")" >/dev/null
done
gh pr create --repo microsoft/winget-pkgs --head "h4nz4:$branch" --base master \
  --title "New version: h4nz4.vanitor version $v" \
  --body "New version of h4nz4.vanitor, built and published by the release workflow: https://github.com/$repo/releases/tag/v$v"
