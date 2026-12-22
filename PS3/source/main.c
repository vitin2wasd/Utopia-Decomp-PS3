/*
 * Sonic Utopia PS3 port - PSL1GHT homebrew.
 *
 * Renders the Green Hill "Sandbox" level and Sonic, with a third person
 * camera and gamepad controls. All game data comes from data/gamedata.bin,
 * which is embedded into the EBOOT image (see source/data.S).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <malloc.h>
#include <math.h>
#include <ppu-types.h>

#include <sys/process.h>
#include <sys/systime.h>
#include <sysutil/sysutil.h>
#include <sysutil/video.h>
#include <io/pad.h>
#include <rsx/rsx.h>
#include <rsx/rsxcgc.h>

extern const u8 gamedata_bin[];
extern const u8 gamedata_bin_end[];

SYS_PROCESS_PARAM(1001, 0x100000);

#define CB_SIZE               0x80000
#define HOST_ADDR_ALIGNMENT   (1024 * 1024)
#define HOSTBUFFER_SIZE       (32 * 1024 * 1024)
#define FRAME_BUFFER_COUNT    2
#define GCM_LABEL_INDEX       255
#define PI_F                  3.14159265358979f

/* ------------------------------------------------------------------ */
/* Data blob layout (must match PS3/tools/export_assets.py)            */
/* ------------------------------------------------------------------ */
#define MAX_TEX    32
#define MAX_MAT    32
#define MAX_MESH   64
#define MAX_SUB    128

typedef struct {
    u32 magic, version, nTex, nMat, nMesh, nSub;
    u32 texTab, matTab, meshTab, subTab;
    u32 collOff;
    f32 spawnX, spawnY, spawnZ;
} BlobHeader;

typedef struct { u32 w, h, off, flags; } TexDesc;
typedef struct { f32 r, g, b; s32 tex; s32 cut; } MatDesc;
typedef struct {
    u32 vboOff, vboBytes, nVert, iboOff, iboBytes, dyn, firstSub, numSubs;
} MeshDesc;
typedef struct { u32 mesh, mat, start, count; } SubDesc;
typedef struct {
    u32 magic, triCount, triOff, cellStartOff, cellIdxOff, cellIdxCount;
    f32 minX, minZ, cell;
    u32 gw, gh;
} CollHdr;

typedef struct {
    u32 w, h;
    u32 rsxOff;
    u8 *rsxPtr;
    int cut;
} Texture;

typedef struct {
    u8 *vbo;
    u8 *ibo;
    u32 vboRsx, iboRsx;
    u32 nVert, nIndex;
    u32 firstSub, numSubs;
    u32 dyn;
} Mesh;

static const BlobHeader *g_hdr;
static const CollHdr *g_coll;

static Texture  g_tex[MAX_TEX];
static MatDesc  g_mat[MAX_MAT];
static Mesh     g_mesh[MAX_MESH];
static SubDesc  g_sub[MAX_SUB];

/* ------------------------------------------------------------------ */
/* RSX / video state                                                   */
/* ------------------------------------------------------------------ */
static gcmContextData *context = NULL;
static u32 curr_fb = 0;
static u32 first_fb = 1;
static u32 display_width = 1280;
static u32 display_height = 720;
static u32 depth_pitch, depth_offset;
static u32 *depth_buffer = NULL;
static u32 color_pitch;
static u32 color_offset[FRAME_BUFFER_COUNT];
static u32 *color_buffer[FRAME_BUFFER_COUNT];
static f32 aspect_ratio = 16.0f / 9.0f;
static videoResolution vResolution;
static u32 sLabelVal = 1;

static void *vp_ucode = NULL;
static void *fp_ucode = NULL;
static rsxVertexProgram *vpo = NULL;
static rsxFragmentProgram *fpo = NULL;
static u32 fp_offset = 0;
static u32 *fp_buffer = NULL;
static s32 textureUnit = 0;

static rsxProgramConst *p_projMatrix, *p_modelViewMatrix, *p_normalMatrix;
static rsxProgramConst *p_lightDir, *p_tint, *p_ambient, *p_lightColor;
static rsxCgcResult vp_result, fp_result;

/* ------------------------------------------------------------------ */
/* Game state                                                          */
/* ------------------------------------------------------------------ */
typedef struct {
    f32 x, y, z;
    f32 vx, vy, vz;
    f32 yaw;            /* facing angle: forward = (-sin, 0, -cos) */
    f32 roll;           /* spin-jump rotation around local X */
    int grounded;
    f32 gnx, gny, gnz;  /* ground normal */
    f32 charge;         /* spindash charge 0..1 */
    f32 camYaw;         /* camera angle, same convention as yaw */
    f32 camDist, camHeight;
    int spinState;
} Player;

static Player pl;
static u32 running = 1;

#define GRAVITY        70.0f
#define ACCEL          75.0f
#define MAX_SPEED      85.0f
#define FRICTION       55.0f
#define JUMP_SPEED     30.0f
#define SPINDASH_MIN   55.0f
#define SPINDASH_MAX   140.0f
#define GROUND_SNAP    1.4f
#define EYE_HEIGHT     0.75f

/* ------------------------------------------------------------------ */
/* Tiny vector / matrix helpers (column-major 4x4)                     */
/* ------------------------------------------------------------------ */
static void mat4_identity(f32 *m)
{
    memset(m, 0, 16 * sizeof(f32));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void mat4_mul(f32 *out, const f32 *a, const f32 *b)
{
    f32 t[16];
    int r, c;
    for (c = 0; c < 4; c++) {
        for (r = 0; r < 4; r++) {
            t[c * 4 + r] = a[0 * 4 + r] * b[c * 4 + 0] + a[1 * 4 + r] * b[c * 4 + 1] +
                           a[2 * 4 + r] * b[c * 4 + 2] + a[3 * 4 + r] * b[c * 4 + 3];
        }
    }
    memcpy(out, t, sizeof(t));
}

static void mat4_perspective(f32 *m, f32 fovy_rad, f32 aspect, f32 nearp, f32 farp)
{
    f32 f = 1.0f / tanf(fovy_rad * 0.5f);
    memset(m, 0, 16 * sizeof(f32));
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (farp + nearp) / (nearp - farp);
    m[11] = -1.0f;
    m[14] = (2.0f * farp * nearp) / (nearp - farp);
}

static void vec3_cross(f32 *o, const f32 *a, const f32 *b)
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static f32 vec3_dot(const f32 *a, const f32 *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static void vec3_norm(f32 *v)
{
    f32 l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l > 1e-9f) {
        v[0] /= l; v[1] /= l; v[2] /= l;
    }
}

static void mat4_lookat(f32 *m, const f32 *eye, const f32 *target, const f32 *up)
{
    f32 f[3] = { target[0] - eye[0], target[1] - eye[1], target[2] - eye[2] };
    f32 s[3], u[3];
    vec3_norm(f);
    vec3_cross(s, f, up);
    vec3_norm(s);
    vec3_cross(u, s, f);
    m[0] = s[0]; m[1] = u[0]; m[2] = -f[0]; m[3] = 0.0f;
    m[4] = s[1]; m[5] = u[1]; m[6] = -f[1]; m[7] = 0.0f;
    m[8] = s[2]; m[9] = u[2]; m[10] = -f[2]; m[11] = 0.0f;
    m[12] = -vec3_dot(s, eye);
    m[13] = -vec3_dot(u, eye);
    m[14] = vec3_dot(f, eye);
    m[15] = 1.0f;
}

static void mat4_model(f32 *m, f32 px, f32 py, f32 pz, f32 yaw, f32 roll)
{
    /* M = T(p) * Ry(yaw) * Rx(roll), column-major */
    f32 cy = cosf(yaw), sy = sinf(yaw);
    f32 cx = cosf(roll), sx = sinf(roll);
    /* Ry: col0 = (cy, 0, -sy), col1 = (0,1,0), col2 = (sy, 0, cy)
       Rx: col0 = (1,0,0), col1 = (0,cx,sx), col2 = (0,-sx,cx)
       R = Ry * Rx:
       col0 = (cy, 0, -sy)
       col1 = Ry * (0,cx,sx) = (sy*sx, cx, cy*sx)
       col2 = Ry * (0,-sx,cx) = (sy*cx, -sx, cy*cx)
       (for yaw=0: col2=(0,-sx,cx) -> rotating about X by roll) */
    m[0] = cy;        m[1] = 0.0f;  m[2] = -sy;       m[3] = 0.0f;
    m[4] = sy * sx;   m[5] = cx;    m[6] = cy * sx;   m[7] = 0.0f;
    m[8] = sy * cx;   m[9] = -sx;   m[10] = cy * cx;  m[11] = 0.0f;
    m[12] = px;       m[13] = py;   m[14] = pz;       m[15] = 1.0f;
}

static void mat4_transpose(f32 *out, const f32 *in)
{
    f32 t[16];
    int i;
    for (i = 0; i < 16; i++)
        t[i] = in[(i % 4) * 4 + (i / 4)];
    memcpy(out, t, sizeof(t));
}

static void mat4_normal_from_model(f32 *n, const f32 *m)
{
    memset(n, 0, 16 * sizeof(f32));
    n[0] = m[0]; n[1] = m[1]; n[2] = m[2];
    n[4] = m[4]; n[5] = m[5]; n[6] = m[6];
    n[8] = m[8]; n[9] = m[9]; n[10] = m[10];
    n[15] = 1.0f;
}

/* ------------------------------------------------------------------ */
/* Timing                                                              */
/* ------------------------------------------------------------------ */
static u64 now_usec(void)
{
    u64 sec, nsec;
    sysGetCurrentTime(&sec, &nsec);
    return sec * 1000000ULL + nsec / 1000ULL;
}

/* ------------------------------------------------------------------ */
/* Video / RSX setup (from the PSL1GHT rsxtest samples)                */
/* ------------------------------------------------------------------ */
static void waitFinish(void)
{
    rsxSetWriteBackendLabel(context, GCM_LABEL_INDEX, sLabelVal);
    rsxFlushBuffer(context);
    while (*(vu32 *)gcmGetLabelAddress(GCM_LABEL_INDEX) != sLabelVal)
        usleep(30);
    ++sLabelVal;
}

static void waitRSXIdle(void)
{
    rsxSetWriteBackendLabel(context, GCM_LABEL_INDEX, sLabelVal);
    rsxSetWaitLabel(context, GCM_LABEL_INDEX, sLabelVal);
    ++sLabelVal;
    waitFinish();
}

static void setRenderTarget(u32 index)
{
    gcmSurface sf;
    memset(&sf, 0, sizeof(sf));
    sf.colorFormat = GCM_SURFACE_X8R8G8B8;
    sf.colorTarget = GCM_SURFACE_TARGET_0;
    sf.colorLocation[0] = GCM_LOCATION_RSX;
    sf.colorOffset[0] = color_offset[index];
    sf.colorPitch[0] = color_pitch;
    sf.colorLocation[1] = GCM_LOCATION_RSX;
    sf.colorLocation[2] = GCM_LOCATION_RSX;
    sf.colorLocation[3] = GCM_LOCATION_RSX;
    sf.colorPitch[1] = 64;
    sf.colorPitch[2] = 64;
    sf.colorPitch[3] = 64;
    sf.depthFormat = GCM_SURFACE_ZETA_Z24S8;
    sf.depthLocation = GCM_LOCATION_RSX;
    sf.depthOffset = depth_offset;
    sf.depthPitch = depth_pitch;
    sf.type = GCM_SURFACE_TYPE_LINEAR;
    sf.antiAlias = GCM_SURFACE_CENTER_1;
    sf.width = display_width;
    sf.height = display_height;
    sf.x = 0;
    sf.y = 0;
    rsxSetSurface(context, &sf);
}

static void waitflip(void)
{
    while (gcmGetFlipStatus() != 0)
        usleep(200);
    gcmResetFlipStatus();
}

static void flip(void)
{
    if (!first_fb)
        waitflip();
    else
        gcmResetFlipStatus();
    gcmSetFlip(context, curr_fb);
    rsxFlushBuffer(context);
    gcmSetWaitFlip(context);
    curr_fb ^= 1;
    setRenderTarget(curr_fb);
    first_fb = 0;
}

static void initVideoConfiguration(void)
{
    static const u32 ids[] = {
        VIDEO_RESOLUTION_960x1080, VIDEO_RESOLUTION_720, VIDEO_RESOLUTION_480, VIDEO_RESOLUTION_576
    };
    s32 resId = 0, rval = 0;
    size_t i;
    videoConfiguration config;
    videoState state;

    for (i = 0; i < sizeof(ids) / sizeof(ids[0]); i++) {
        rval = videoGetResolutionAvailability(VIDEO_PRIMARY, ids[i], VIDEO_ASPECT_AUTO, 0);
        if (rval != 1)
            continue;
        resId = ids[i];
        rval = videoGetResolution(resId, &vResolution);
        if (!rval)
            break;
    }
    if (rval) {
        printf("video: no usable resolution, falling back to 720p settings\n");
        vResolution.width = 1280;
        vResolution.height = 720;
        resId = VIDEO_RESOLUTION_720;
    }

    memset(&config, 0, sizeof(config));
    config.resolution = (u8)resId;
    config.format = VIDEO_BUFFER_FORMAT_XRGB;
    config.aspect = VIDEO_ASPECT_AUTO;
    config.pitch = vResolution.width * 4;
    rval = videoConfigure(VIDEO_PRIMARY, &config, NULL, 0);
    if (rval)
        printf("video: videoConfigure failed (%d)\n", rval);

    rval = videoGetState(VIDEO_PRIMARY, 0, &state);
    if (!rval) {
        switch (state.displayMode.aspect) {
            case VIDEO_ASPECT_4_3: aspect_ratio = 4.0f / 3.0f; break;
            default: aspect_ratio = 16.0f / 9.0f; break;
        }
    }
    display_width = vResolution.width;
    display_height = vResolution.height;
    printf("video: %ux%u\n", display_width, display_height);
}

static void init_screen(void *host_addr, u32 size)
{
    const u32 zs_depth = 4;
    const u32 color_depth = 4;
    u32 i;

    rsxInit(&context, CB_SIZE, size, host_addr);
    initVideoConfiguration();
    waitRSXIdle();
    gcmSetFlipMode(GCM_FLIP_VSYNC);

    color_pitch = display_width * color_depth;
    depth_pitch = display_width * zs_depth;

    for (i = 0; i < FRAME_BUFFER_COUNT; i++) {
        color_buffer[i] = (u32 *)rsxMemalign(64, display_height * color_pitch);
        rsxAddressToOffset(color_buffer[i], &color_offset[i]);
        gcmSetDisplayBuffer(i, color_offset[i], color_pitch, display_width, display_height);
    }
    depth_buffer = (u32 *)rsxMemalign(64, display_height * depth_pitch);
    rsxAddressToOffset(depth_buffer, &depth_offset);
}

/* ------------------------------------------------------------------ */
/* Shaders (compiled at run time with librsxcgc)                       */
/* ------------------------------------------------------------------ */
extern const u8 shader_vcg[]; extern const u32 shader_vcg_size;
extern const u8 shader_fcg[]; extern const u32 shader_fcg_size;

static void *compile_shader(const char *name, const u8 *text, u32 text_size, const char *profile,
                            rsxCgcResult *res)
{
    const char *args[] = { "-profile", profile, "-quiet" };
    char *source = (char *)malloc(text_size + 1);
    void *prog = NULL;
    memcpy(source, text, text_size);
    source[text_size] = 0;
    rsxCgcCompile(name, source, args, sizeof(args) / sizeof(args[0]), res);
    if (res->log && res->log[0])
        printf("%s: %s\n", name, res->log);
    if (res->errors == 0 && res->program) {
        printf("%s: compiled, %u bytes\n", name, res->size);
        prog = res->program;
    } else {
        printf("%s: compile failed (%d errors)\n", name, res->errors);
    }
    free(source);
    return prog;
}

static int init_shaders(void)
{
    u32 fpsize = 0, vpsize = 0;

    vpo = (rsxVertexProgram *)compile_shader("shader.vcg", shader_vcg, shader_vcg_size, "rsx_vp", &vp_result);
    fpo = (rsxFragmentProgram *)compile_shader("shader.fcg", shader_fcg, shader_fcg_size, "rsx_fp", &fp_result);
    if (!vpo || !fpo)
        return 0;

    rsxVertexProgramGetUCode(vpo, &vp_ucode, &vpsize);
    p_projMatrix = rsxVertexProgramGetConst(vpo, "projMatrix");
    p_modelViewMatrix = rsxVertexProgramGetConst(vpo, "modelViewMatrix");
    p_normalMatrix = rsxVertexProgramGetConst(vpo, "normalMatrix");

    rsxFragmentProgramGetUCode(fpo, &fp_ucode, &fpsize);
    fp_buffer = (u32 *)rsxMemalign(64, fpsize);
    memcpy(fp_buffer, fp_ucode, fpsize);
    rsxAddressToOffset(fp_buffer, &fp_offset);

    textureUnit = rsxFragmentProgramGetAttribIndex(fpo, "texture");
    p_lightDir = rsxFragmentProgramGetConst(fpo, "lightDir");
    p_tint = rsxFragmentProgramGetConst(fpo, "tint");
    p_ambient = rsxFragmentProgramGetConst(fpo, "ambient");
    p_lightColor = rsxFragmentProgramGetConst(fpo, "lightColor");
    printf("shaders ready: vp %u bytes, fp %u bytes, texture unit %d\n", vpsize, fpsize, textureUnit);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Game data loading                                                   */
/* ------------------------------------------------------------------ */
static int load_data(void)
{
    u32 i;

    g_hdr = (const BlobHeader *)gamedata_bin;
    if (g_hdr->magic != 0x50545553) {
        printf("data: bad magic %08x\n", g_hdr->magic);
        return 0;
    }
    printf("data: %u textures, %u materials, %u meshes, %u submeshes\n",
           g_hdr->nTex, g_hdr->nMat, g_hdr->nMesh, g_hdr->nSub);
    if (g_hdr->nTex > MAX_TEX || g_hdr->nMat > MAX_MAT || g_hdr->nMesh > MAX_MESH || g_hdr->nSub > MAX_SUB)
        return 0;

    g_coll = (const CollHdr *)(gamedata_bin + g_hdr->collOff);
    printf("data: collision tris %u, grid %ux%u, cells %u\n", g_coll->triCount, g_coll->gw, g_coll->gh,
           g_coll->cellIdxCount);

    for (i = 0; i < g_hdr->nTex; i++) {
        const TexDesc *td = (const TexDesc *)(gamedata_bin + g_hdr->texTab) + i;
        u32 bytes = td->w * td->h * 4;
        g_tex[i].w = td->w;
        g_tex[i].h = td->h;
        g_tex[i].cut = (td->flags & 1);
        g_tex[i].rsxPtr = (u8 *)rsxMemalign(128, bytes);
        memcpy(g_tex[i].rsxPtr, gamedata_bin + td->off, bytes);
        rsxAddressToOffset(g_tex[i].rsxPtr, &g_tex[i].rsxOff);
    }
    for (i = 0; i < g_hdr->nMat; i++)
        g_mat[i] = ((const MatDesc *)(gamedata_bin + g_hdr->matTab))[i];

    for (i = 0; i < g_hdr->nMesh; i++) {
        const MeshDesc *md = (const MeshDesc *)(gamedata_bin + g_hdr->meshTab) + i;
        g_mesh[i].nVert = md->nVert;
        g_mesh[i].nIndex = md->iboBytes / 2;
        g_mesh[i].firstSub = md->firstSub;
        g_mesh[i].numSubs = md->numSubs;
        g_mesh[i].dyn = md->dyn;
        g_mesh[i].vbo = (u8 *)rsxMemalign(128, md->vboBytes);
        memcpy(g_mesh[i].vbo, gamedata_bin + md->vboOff, md->vboBytes);
        rsxAddressToOffset(g_mesh[i].vbo, &g_mesh[i].vboRsx);
        g_mesh[i].ibo = (u8 *)rsxMemalign(128, md->iboBytes);
        memcpy(g_mesh[i].ibo, gamedata_bin + md->iboOff, md->iboBytes);
        rsxAddressToOffset(g_mesh[i].ibo, &g_mesh[i].iboRsx);
    }
    for (i = 0; i < g_hdr->nSub; i++)
        g_sub[i] = ((const SubDesc *)(gamedata_bin + g_hdr->subTab))[i];
    return 1;
}

/* ------------------------------------------------------------------ */
/* Collision query: highest terrainTop surface at (x, z) <= maxY       */
/* ------------------------------------------------------------------ */
static int ground_query(f32 x, f32 z, f32 maxY, f32 *outY, f32 *outN)
{
    int cx = (int)floorf((x - g_coll->minX) / g_coll->cell);
    int cz = (int)floorf((z - g_coll->minZ) / g_coll->cell);
    u32 cell, k;
    u32 s0, s1;
    const u32 *cs;
    const u32 *ci;
    const f32 *tris;
    int found = 0;
    f32 bestY = -1e30f;
    f32 bn[3] = { 0.0f, 1.0f, 0.0f };

    if (cx < 0 || cz < 0 || (u32)cx >= g_coll->gw || (u32)cz >= g_coll->gh)
        return 0;
    cell = (u32)cz * g_coll->gw + (u32)cx;
    cs = (const u32 *)(gamedata_bin + g_coll->cellStartOff);
    ci = (const u32 *)(gamedata_bin + g_coll->cellIdxOff);
    tris = (const f32 *)(gamedata_bin + g_coll->triOff);
    s0 = cs[cell];
    s1 = cs[cell + 1];

    for (k = s0; k < s1; k++) {
        const f32 *t = tris + (size_t)ci[k] * 9;
        f32 ax = t[0], ay = t[1], az = t[2];
        f32 bx = t[3], by = t[4], bz = t[5];
        f32 cx2 = t[6], cy2 = t[7], cz2 = t[8];
        f32 d = (bz - cz2) * (ax - cx2) + (cx2 - bx) * (az - cz2);
        f32 l0, l1, l2, y;
        if (fabsf(d) < 1e-9f)
            continue;
        l0 = ((bz - cz2) * (x - cx2) + (cx2 - bx) * (z - cz2)) / d;
        l1 = ((cz2 - az) * (x - cx2) + (ax - cx2) * (z - cz2)) / d;
        l2 = 1.0f - l0 - l1;
        if (l0 < -0.001f || l1 < -0.001f || l2 < -0.001f)
            continue;
        y = ay * l0 + by * l1 + cy2 * l2;
        if (y > maxY)
            continue;
        if (!found || y > bestY) {
            f32 ux = bx - ax, uy = by - ay, uz = bz - az;
            f32 vx = cx2 - ax, vy = cy2 - ay, vz = cz2 - az;
            f32 nx = uy * vz - uz * vy;
            f32 ny = uz * vx - ux * vz;
            f32 nz = ux * vy - uy * vx;
            f32 l;
            if (ny < 0.0f) { nx = -nx; ny = -ny; nz = -nz; }
            l = sqrtf(nx * nx + ny * ny + nz * nz);
            if (l < 1e-9f)
                l = 1.0f;
            found = 1;
            bestY = y;
            bn[0] = nx / l; bn[1] = ny / l; bn[2] = nz / l;
        }
    }
    if (found) {
        *outY = bestY;
        outN[0] = bn[0]; outN[1] = bn[1]; outN[2] = bn[2];
    }
    return found;
}

/* ------------------------------------------------------------------ */
/* Player update                                                       */
/* ------------------------------------------------------------------ */
static void respawn(Player *p)
{
    p->x = g_hdr->spawnX;
    p->z = g_hdr->spawnZ;
    {
        f32 gy, gn[3];
        if (ground_query(p->x, p->z, 1e9f, &gy, gn))
            p->y = gy;
        else
            p->y = g_hdr->spawnY;
        p->gnx = gn[0]; p->gny = gn[1]; p->gnz = gn[2];
    }
    p->vx = p->vy = p->vz = 0.0f;
    p->yaw = 0.0f;
    p->roll = 0.0f;
    p->camYaw = 0.0f;
    p->grounded = 1;
    p->charge = 0.0f;
    p->spinState = 0;
    p->camDist = 6.5f;
    p->camHeight = 2.5f;
}

static void update_player(Player *p, f32 dt, f32 inX, f32 inY, f32 camX, int jumpPressed, int jumpHeld,
                          int dashHeld, int dashReleased, int resetPressed)
{
    f32 camFx, camFz, camRx, camRz;
    f32 wishX = 0.0f, wishZ = 0.0f, wishLen;
    f32 hs;

    if (resetPressed) {
        respawn(p);
        return;
    }

    /* camera rotation with right stick */
    p->camYaw -= camX * 2.2f * dt;
    if (p->camYaw > PI_F) p->camYaw -= 2.0f * PI_F;
    if (p->camYaw < -PI_F) p->camYaw += 2.0f * PI_F;

    camFx = -sinf(p->camYaw); camFz = -cosf(p->camYaw);
    camRx = cosf(p->camYaw);  camRz = -sinf(p->camYaw);

    wishX = camRx * inX + camFx * inY;
    wishZ = camRz * inX + camFz * inY;
    wishLen = sqrtf(wishX * wishX + wishZ * wishZ);
    if (wishLen > 1.0f) {
        wishX /= wishLen; wishZ /= wishLen; wishLen = 1.0f;
    }
    if (wishLen < 0.12f) {
        wishX = wishZ = wishLen = 0.0f;
    }

    if (p->grounded) {
        f32 nx = p->gnx, ny = p->gny, nz = p->gnz;
        /* slope-projected velocity */
        f32 vn = p->vx * nx + p->vy * ny + p->vz * nz;
        p->vx -= nx * vn; p->vy -= ny * vn; p->vz -= nz * vn;

        if (dashHeld) {
            /* charge spindash, hold still */
            p->charge += dt * 1.7f;
            if (p->charge > 1.0f) p->charge = 1.0f;
            p->vx *= (1.0f - 6.0f * dt);
            p->vz *= (1.0f - 6.0f * dt);
        } else if (wishLen > 0.0f) {
            f32 acc = ACCEL * (0.55f + 0.45f * wishLen);
            p->vx += wishX * acc * dt;
            p->vz += wishZ * acc * dt;
            /* turn Sonic toward the wish direction, but allow drifting */
            if (p->charge > 0.01f) {
                /* release spindash: launch along facing */
                f32 speed = SPINDASH_MIN + (SPINDASH_MAX - SPINDASH_MIN) * sqrtf(p->charge);
                p->vx = -sinf(p->yaw) * speed;
                p->vz = -cosf(p->yaw) * speed;
                p->charge = 0.0f;
            }
        } else {
            if (p->charge > 0.01f) {
                f32 speed = SPINDASH_MIN + (SPINDASH_MAX - SPINDASH_MIN) * sqrtf(p->charge);
                p->vx = -sinf(p->yaw) * speed;
                p->vz = -cosf(p->yaw) * speed;
                p->charge = 0.0f;
            } else {
                f32 sp = sqrtf(p->vx * p->vx + p->vz * p->vz);
                if (sp > 0.0f) {
                    f32 dec = FRICTION * dt;
                    if (dec > sp) dec = sp;
                    p->vx -= p->vx / sp * dec;
                    p->vz -= p->vz / sp * dec;
                }
            }
        }
        if (dashReleased && p->charge > 0.01f) {
            f32 speed = SPINDASH_MIN + (SPINDASH_MAX - SPINDASH_MIN) * sqrtf(p->charge);
            p->vx = -sinf(p->yaw) * speed;
            p->vz = -cosf(p->yaw) * speed;
            p->charge = 0.0f;
        }

        hs = sqrtf(p->vx * p->vx + p->vz * p->vz);
        if (hs > MAX_SPEED) {
            p->vx *= MAX_SPEED / hs;
            p->vz *= MAX_SPEED / hs;
        }

        if (jumpPressed) {
            p->vy = JUMP_SPEED + p->vy;
            if (p->vy < JUMP_SPEED) p->vy = JUMP_SPEED;
            p->grounded = 0;
            p->spinState = 1;
            p->roll = 0.0f;
        } else {
            /* stick to the ground: move, then re-query the surface */
            f32 gy, gn[3], oldx = p->x, oldy = p->y, oldz = p->z;
            p->x += p->vx * dt;
            p->z += p->vz * dt;
            p->y += p->vy * dt;
            if (ground_query(p->x, p->z, oldy + GROUND_SNAP, &gy, gn) && gn[1] > 0.35f) {
                if (gy >= p->y - GROUND_SNAP) {
                    p->y = gy;
                    p->gnx = gn[0]; p->gny = gn[1]; p->gnz = gn[2];
                } else {
                    /* surface is far below: walked off a drop, start falling */
                    p->grounded = 0;
                    p->spinState = 0;
                }
            } else {
                /* no walkable ground at the new position: blocked, or off the map */
                p->x = oldx; p->z = oldz;
                if (ground_query(p->x, p->z, oldy + GROUND_SNAP, &gy, gn) && gn[1] > 0.35f) {
                    p->y = gy;
                    p->gnx = gn[0]; p->gny = gn[1]; p->gnz = gn[2];
                    /* stop pushing into the blocked direction */
                    p->vx *= 0.5f; p->vz *= 0.5f;
                } else {
                    p->vx *= 0.3f; p->vz *= 0.3f;
                    p->grounded = 0;
                }
            }
        }
    } else {
        /* airborne */
        f32 oldy = p->y;
        p->vy -= GRAVITY * dt;
        p->x += p->vx * dt;
        p->y += p->vy * dt;
        p->z += p->vz * dt;
        if (p->spinState)
            p->roll += dt * 14.0f;

        {
            f32 gy, gn[3];
            /* search from the height we started this step at, so a fast fall
               cannot skip through the surface between two frames */
            if (p->vy <= 0.0f && ground_query(p->x, p->z, oldy + 0.05f, &gy, gn)) {
                if (p->y <= gy + 0.05f) {
                    p->y = gy;
                    p->gnx = gn[0]; p->gny = gn[1]; p->gnz = gn[2];
                    p->grounded = 1;
                    p->spinState = 0;
                    p->roll = 0.0f;
                    p->vy = 0.0f;
                }
            }
        }
    }

    /* facing */
    hs = sqrtf(p->vx * p->vx + p->vz * p->vz);
    if (hs > 3.0f) {
        f32 target = atan2f(-p->vx, -p->vz);
        f32 diff = target - p->yaw;
        while (diff > PI_F) diff -= 2.0f * PI_F;
        while (diff < -PI_F) diff += 2.0f * PI_F;
        p->yaw += diff * (dt * 14.0f > 1.0f ? 1.0f : dt * 14.0f);
    }

    /* camera follows behind the running direction a little */
    if (fabsf(camX) < 0.15f && hs > 12.0f) {
        f32 target = atan2f(-p->vx, -p->vz);
        f32 diff = target - p->camYaw;
        while (diff > PI_F) diff -= 2.0f * PI_F;
        while (diff < -PI_F) diff += 2.0f * PI_F;
        p->camYaw += diff * (dt * 1.3f > 1.0f ? 1.0f : dt * 1.3f);
    }

    /* fell out of the world */
    if (p->y < -250.0f)
        respawn(p);
}

/* ------------------------------------------------------------------ */
/* Rendering                                                           */
/* ------------------------------------------------------------------ */
static void setDrawEnv(void)
{
    f32 scale[4], offset[4];
    int i;
    u16 x = 0, y = 0, w = (u16)display_width, h = (u16)display_height;

    rsxSetColorMask(context, GCM_COLOR_MASK_B | GCM_COLOR_MASK_G | GCM_COLOR_MASK_R | GCM_COLOR_MASK_A);
    rsxSetColorMaskMrt(context, 0);

    scale[0] = w * 0.5f;
    scale[1] = h * -0.5f;
    scale[2] = 0.5f;
    scale[3] = 0.0f;
    offset[0] = x + w * 0.5f;
    offset[1] = y + h * 0.5f;
    offset[2] = 0.5f;
    offset[3] = 0.0f;
    rsxSetViewport(context, x, y, w, h, 0.0f, 1.0f, scale, offset);
    rsxSetScissor(context, x, y, w, h);

    rsxSetDepthTestEnable(context, GCM_TRUE);
    rsxSetDepthFunc(context, GCM_LESS);
    rsxSetShadeModel(context, GCM_SHADE_MODEL_SMOOTH);
    rsxSetDepthWriteEnable(context, 1);
    rsxSetFrontFace(context, GCM_FRONTFACE_CCW);
    rsxSetCullFaceEnable(context, GCM_FALSE);
    rsxSetBlendEnable(context, GCM_FALSE);

    for (i = 0; i < 8; i++)
        rsxSetViewportClip(context, i, display_width, display_height);
}

static void bind_texture(u32 index)
{
    gcmTexture texture;
    Texture *t = &g_tex[index];

    rsxInvalidateTextureCache(context, GCM_INVALIDATE_TEXTURE);
    memset(&texture, 0, sizeof(texture));
    texture.format = (GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN);
    texture.mipmap = 1;
    texture.dimension = GCM_TEXTURE_DIMS_2D;
    texture.cubemap = GCM_FALSE;
    texture.remap = ((GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_B_SHIFT) |
                     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_G_SHIFT) |
                     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_R_SHIFT) |
                     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_A_SHIFT) |
                     (GCM_TEXTURE_REMAP_COLOR_B << GCM_TEXTURE_REMAP_COLOR_B_SHIFT) |
                     (GCM_TEXTURE_REMAP_COLOR_G << GCM_TEXTURE_REMAP_COLOR_G_SHIFT) |
                     (GCM_TEXTURE_REMAP_COLOR_R << GCM_TEXTURE_REMAP_COLOR_R_SHIFT) |
                     (GCM_TEXTURE_REMAP_COLOR_A << GCM_TEXTURE_REMAP_COLOR_A_SHIFT));
    texture.width = t->w;
    texture.height = t->h;
    texture.depth = 1;
    texture.location = GCM_LOCATION_RSX;
    texture.pitch = t->w * 4;
    texture.offset = t->rsxOff;
    rsxLoadTexture(context, (u8)textureUnit, &texture);
    rsxTextureControl(context, (u8)textureUnit, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
    rsxTextureFilter(context, (u8)textureUnit, 0, GCM_TEXTURE_LINEAR, GCM_TEXTURE_LINEAR,
                     GCM_TEXTURE_CONVOLUTION_QUINCUNX);
    rsxTextureWrapMode(context, (u8)textureUnit, GCM_TEXTURE_REPEAT, GCM_TEXTURE_REPEAT,
                       GCM_TEXTURE_REPEAT, 0, GCM_TEXTURE_ZFUNC_LESS, 0);
}

static void draw_mesh(u32 meshIdx, const f32 *proj, const f32 *view, const f32 *model)
{
    Mesh *m = &g_mesh[meshIdx];
    f32 mv[16], mvT[16], projT[16], nrmT[16];
    f32 nrmMat[16];
    f32 lightDir[3] = { 0.42f, 0.80f, -0.42f };
    u32 s;
    f32 h; u16 w;

    if (model) {
        mat4_mul(mv, view, model);
        mat4_normal_from_model(nrmMat, model);
    } else {
        memcpy(mv, view, sizeof(mv));
        mat4_identity(nrmMat);
    }
    vec3_norm(lightDir);

    /* Cg expects row-major float4x4 constants; our matrices are column-major */
    mat4_transpose(projT, proj);
    mat4_transpose(mvT, mv);
    mat4_transpose(nrmT, nrmMat);

    rsxLoadVertexProgram(context, vpo, vp_ucode);
    rsxSetVertexProgramParameter(context, vpo, p_projMatrix, projT);
    rsxSetVertexProgramParameter(context, vpo, p_modelViewMatrix, mvT);
    rsxSetVertexProgramParameter(context, vpo, p_normalMatrix, nrmT);

    rsxSetFragmentProgramParameter(context, fpo, p_lightDir, lightDir, fp_offset, GCM_LOCATION_RSX);
    rsxSetFragmentProgramParameter(context, fpo, p_ambient, &(f32){ 0.55f }, fp_offset, GCM_LOCATION_RSX);
    rsxSetFragmentProgramParameter(context, fpo, p_lightColor, &(f32){ 0.65f }, fp_offset, GCM_LOCATION_RSX);

    /* vertex array layout: pos(12) normal(12) uv(8) = 32 bytes */
    {
        u32 offset;
        rsxAddressToOffset(m->vbo + 0, &offset);
        rsxBindVertexArrayAttrib(context, GCM_VERTEX_ATTRIB_POS, 0, offset, 32, 3, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
        rsxAddressToOffset(m->vbo + 12, &offset);
        rsxBindVertexArrayAttrib(context, GCM_VERTEX_ATTRIB_NORMAL, 0, offset, 32, 3, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
        rsxAddressToOffset(m->vbo + 24, &offset);
        rsxBindVertexArrayAttrib(context, GCM_VERTEX_ATTRIB_TEX0, 0, offset, 32, 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    }

    rsxLoadFragmentProgramLocation(context, fpo, fp_offset, GCM_LOCATION_RSX);
    rsxSetUserClipPlaneControl(context, GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE,
                               GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE,
                               GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE);

    for (s = m->firstSub; s < m->firstSub + m->numSubs; s++) {
        const SubDesc *sd = &g_sub[s];
        const MatDesc *md = &g_mat[sd->mat];
        f32 tint[3];
        u32 texIdx;
        if (sd->count == 0)
            continue;
        texIdx = (md->tex >= 0) ? (u32)md->tex : 0;
        tint[0] = md->r; tint[1] = md->g; tint[2] = md->b;
        bind_texture(texIdx);
        rsxSetFragmentProgramParameter(context, fpo, p_tint, tint, fp_offset, GCM_LOCATION_RSX);
        if (md->cut && g_tex[texIdx].cut) {
            rsxSetAlphaTestEnable(context, GCM_TRUE);
            rsxSetAlphaFunc(context, GCM_GREATER, 0x80);
        } else {
            rsxSetAlphaTestEnable(context, GCM_FALSE);
        }
        rsxDrawIndexArray(context, GCM_TYPE_TRIANGLES, m->iboRsx + sd->start * 2, sd->count,
                          GCM_INDEX_TYPE_16B, GCM_LOCATION_RSX);
    }
    rsxSetAlphaTestEnable(context, GCM_FALSE);
    (void)h; (void)w;
}

static void drawFrame(const Player *p)
{
    f32 proj[16], view[16], model[16];
    f32 eye[3], target[3], up[3] = { 0.0f, 1.0f, 0.0f };
    f32 camFx = -sinf(p->camYaw), camFz = -cosf(p->camYaw);
    u32 i;
    u32 sonicIdx = 0;
    int hasSonic = 0;

    setDrawEnv();
    rsxSetClearColor(context, 0x0078b4e6);
    rsxSetClearDepthStencil(context, 0xffffff00);
    rsxClearSurface(context, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A | GCM_CLEAR_S | GCM_CLEAR_Z);
    rsxSetZMinMaxControl(context, GCM_FALSE, GCM_TRUE, GCM_FALSE);

    eye[0] = p->x - camFx * p->camDist;
    eye[1] = p->y + p->camHeight;
    eye[2] = p->z - camFz * p->camDist;
    target[0] = p->x + camFx * 3.0f;
    target[1] = p->y + EYE_HEIGHT + 0.25f;
    target[2] = p->z + camFz * 3.0f;

    mat4_lookat(view, eye, target, up);
    mat4_perspective(proj, 62.0f * PI_F / 180.0f, aspect_ratio, 0.3f, 5500.0f);

    for (i = 0; i < g_hdr->nMesh; i++) {
        if (g_mesh[i].dyn) {
            sonicIdx = i;
            hasSonic = 1;
            continue;
        }
        draw_mesh(i, proj, view, NULL);
    }
    if (hasSonic) {
        mat4_model(model, p->x, p->y, p->z, p->yaw, p->roll);
        draw_mesh(sonicIdx, proj, view, model);
    }
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */
static void program_exit_callback(void)
{
    gcmSetWaitFlip(context);
    rsxFinish(context, 1);
}

static void sysutil_exit_callback(u64 status, u64 param, void *usrdata)
{
    (void)param; (void)usrdata;
    switch (status) {
        case SYSUTIL_EXIT_GAME:
            running = 0;
            break;
        default:
            break;
    }
}

int main(int argc, const char *argv[])
{
    void *host_addr;
    padInfo padinfo;
    padData paddata;
    u64 last;
    int padConnected = 0;

    (void)argc; (void)argv;
    printf("Sonic Utopia PS3 port starting, data blob %u bytes\n",
           (u32)(gamedata_bin_end - gamedata_bin));

    host_addr = memalign(HOST_ADDR_ALIGNMENT, HOSTBUFFER_SIZE);
    if (!host_addr) {
        printf("failed to allocate host buffer\n");
        return 1;
    }
    memset(&paddata, 0, sizeof(paddata));

    init_screen(host_addr, HOSTBUFFER_SIZE);
    ioPadInit(7);

    if (!load_data()) {
        printf("failed to load game data\n");
        return 1;
    }
    if (!init_shaders()) {
        printf("failed to compile shaders\n");
        return 1;
    }

    atexit(program_exit_callback);
    sysUtilRegisterCallback(0, sysutil_exit_callback, NULL);

    setDrawEnv();
    setRenderTarget(curr_fb);
    respawn(&pl);
    printf("spawn at %.2f %.2f %.2f\n", pl.x, pl.y, pl.z);

    last = now_usec();
    while (running) {
        f32 dt;
        f32 inX = 0.0f, inY = 0.0f, camX = 0.0f;
        int jumpPressed = 0, dashHeld = 0, dashReleased = 0, resetPressed = 0;
        static int prevJump = 0, prevDash = 0, prevReset = 0;
        int jump, dash, reset;

        sysUtilCheckCallback();
        ioPadGetInfo(&padinfo);
        padConnected = 0;
        if (padinfo.status[0]) {
            ioPadGetData(0, &paddata);
            padConnected = 1;
        }

        if (padConnected) {
            f32 lx = ((f32)paddata.ANA_L_H - 128.0f) / 127.0f;
            f32 ly = ((f32)paddata.ANA_L_V - 128.0f) / 127.0f;
            f32 rx = ((f32)paddata.ANA_R_H - 128.0f) / 127.0f;
            /* analog stick up is 0, down is 255 */
            inX = lx;
            inY = -ly;
            camX = rx;
            if (paddata.BTN_LEFT) inX = -1.0f;
            if (paddata.BTN_RIGHT) inX = 1.0f;
            if (paddata.BTN_UP) inY = 1.0f;
            if (paddata.BTN_DOWN) inY = -1.0f;
            if (paddata.BTN_L1) camX = -1.0f;
            if (paddata.BTN_R1) camX = 1.0f;
            if (paddata.BTN_START)
                running = 0;

            jump = paddata.BTN_CROSS ? 1 : 0;
            dash = (paddata.BTN_SQUARE || paddata.BTN_CIRCLE) ? 1 : 0;
            reset = paddata.BTN_TRIANGLE ? 1 : 0;
            jumpPressed = jump && !prevJump;
            dashHeld = dash;
            dashReleased = !dash && prevDash;
            resetPressed = reset && !prevReset;
            prevJump = jump;
            prevDash = dash;
            prevReset = reset;
        }

        {
            u64 now = now_usec();
            dt = (f32)(now - last) / 1000000.0f;
            last = now;
            if (dt > 0.05f) dt = 0.05f;
            if (dt < 0.0f) dt = 0.0f;
        }

        update_player(&pl, dt, inX, inY, camX, jumpPressed, 0, dashHeld, dashReleased, resetPressed);
        drawFrame(&pl);
        flip();
    }

    printf("Sonic Utopia PS3 port exiting\n");
    return 0;
}
